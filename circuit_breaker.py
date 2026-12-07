"""
Circuit Breakers & Guardrails for Agentic Loop Engineering.
===========================================================
Protects against:
1. Infinite QA loops (hard cap: max 5 clarifying questions).
2. Question stagnation / repetitive questions (similarity & token overlap detection).
3. Infinite topic revision cycles (hard cap: max 2 revisions per confirmation topic).
4. Runaway session turns (hard cap: max 20 total turns per session).
5. LangGraph runaway recursions (explicit recursion_limit configuration).
"""

import os
import re
import difflib
from typing import List, Dict, Any, Optional, Tuple


class CircuitBreakerConfig:
    """Configurable safety thresholds for Loop Engineering guardrails."""
    MAX_QA_QUESTIONS: int = int(os.getenv("MAX_QA_QUESTIONS", "5"))
    MAX_REVISIONS_PER_TOPIC: int = int(os.getenv("MAX_REVISIONS_PER_TOPIC", "2"))
    MAX_SESSION_TURNS: int = int(os.getenv("MAX_SESSION_TURNS", "20"))
    STAGNATION_SIMILARITY_THRESHOLD: float = float(os.getenv("STAGNATION_SIMILARITY_THRESHOLD", "0.72"))
    DEFAULT_RECURSION_LIMIT: int = int(os.getenv("DEFAULT_RECURSION_LIMIT", "30"))


class SessionLoopGuard:
    """Session-scoped guardrail tracker and circuit breaker enforcer."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.questions_asked: List[str] = []
        self.topics_presented: List[str] = []
        self.topic_revisions: Dict[str, int] = {}
        self.total_turns: int = 0
        self.stagnation_incidents: List[Dict[str, Any]] = []

    def check_ask_question(self, question: str) -> Tuple[bool, Optional[str]]:
        """
        Evaluates whether a new clarifying question is allowed or should be blocked.
        Returns: (allowed: bool, reason_or_error: Optional[str])
        """
        # 1. Hard Question Cap Check
        if len(self.questions_asked) >= CircuitBreakerConfig.MAX_QA_QUESTIONS:
            return (
                False,
                f"Maximum QA question limit ({CircuitBreakerConfig.MAX_QA_QUESTIONS}) reached",
            )

        # 2. Session Turn Cap Check
        if self.total_turns >= CircuitBreakerConfig.MAX_SESSION_TURNS:
            return (
                False,
                f"Maximum session turns limit ({CircuitBreakerConfig.MAX_SESSION_TURNS}) reached",
            )

        # 3. Question Stagnation / Redundancy Detector
        clean_new = self._clean_text(question)
        for prev_q in self.questions_asked:
            clean_prev = self._clean_text(prev_q)
            similarity = self._compute_similarity(clean_new, clean_prev)
            if similarity >= CircuitBreakerConfig.STAGNATION_SIMILARITY_THRESHOLD:
                incident = {
                    "attempted_question": question,
                    "similar_to": prev_q,
                    "similarity": round(similarity, 3),
                }
                self.stagnation_incidents.append(incident)
                return (
                    False,
                    f"Question stagnation detected (similarity score {similarity:.2f} matches previous question: '{prev_q[:60]}...')",
                )

        return True, None

    def record_question(self, question: str) -> None:
        """Records an accepted clarifying question."""
        self.questions_asked.append(question.strip())
        self.total_turns += 1

    def check_topic_confirmation(self, topic_name: str, content: str) -> Tuple[bool, Optional[str]]:
        """
        Evaluates whether a topic revision is allowed or if revision cap has been reached.
        Returns: (allowed: bool, reason_or_error: Optional[str])
        """
        clean_topic = re.sub(r"\[.*?revision.*?\]", "", topic_name, flags=re.IGNORECASE).strip()
        is_revision = (
            "[revision]" in topic_name.lower()
            or "revision" in topic_name.lower()
            or "[revision]" in content.lower()
        )

        if is_revision:
            current_revs = self.topic_revisions.get(clean_topic, 0) + 1
            if current_revs > CircuitBreakerConfig.MAX_REVISIONS_PER_TOPIC:
                return (
                    False,
                    f"Maximum revisions ({CircuitBreakerConfig.MAX_REVISIONS_PER_TOPIC}) reached for topic '{clean_topic}'",
                )

        return True, None

    def record_topic(self, topic_name: str, content: str) -> None:
        """Records a presented topic and tracks revision counts."""
        clean_topic = re.sub(r"\[.*?revision.*?\]", "", topic_name, flags=re.IGNORECASE).strip()
        is_revision = (
            "[revision]" in topic_name.lower()
            or "revision" in topic_name.lower()
            or "[revision]" in content.lower()
        )

        if is_revision:
            self.topic_revisions[clean_topic] = self.topic_revisions.get(clean_topic, 0) + 1

        self.topics_presented.append(topic_name.strip())
        self.total_turns += 1

    def get_metrics(self) -> Dict[str, Any]:
        """Returns diagnostic metrics for session loop execution."""
        return {
            "session_id": self.session_id,
            "questions_count": len(self.questions_asked),
            "max_questions": CircuitBreakerConfig.MAX_QA_QUESTIONS,
            "total_turns": self.total_turns,
            "topic_revisions": dict(self.topic_revisions),
            "stagnation_incidents_count": len(self.stagnation_incidents),
            "stagnation_incidents": list(self.stagnation_incidents),
        }

    def reset(self) -> None:
        """Resets session tracking state."""
        self.questions_asked.clear()
        self.topics_presented.clear()
        self.topic_revisions.clear()
        self.total_turns = 0
        self.stagnation_incidents.clear()

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", " ", text)
        return " ".join(text.split())

    @classmethod
    def _compute_similarity(cls, text1: str, text2: str) -> float:
        """Combines character sequence similarity with token Jaccard overlap."""
        if not text1 or not text2:
            return 0.0

        # 1. Sequence ratio
        seq_ratio = difflib.SequenceMatcher(None, text1, text2).ratio()

        # 2. Token Jaccard overlap
        tokens1 = set(text1.split())
        tokens2 = set(text2.split())
        if not tokens1 or not tokens2:
            return seq_ratio

        jaccard = len(tokens1 & tokens2) / len(tokens1 | tokens2)
        # Weighted blend (50% sequence, 50% token vocabulary overlap)
        return round(0.5 * seq_ratio + 0.5 * jaccard, 3)


# --- Registry and Context Resolution ---

_session_guards: Dict[str, SessionLoopGuard] = {}


def get_session_loop_guard(session_id: Optional[str] = None) -> SessionLoopGuard:
    """
    Retrieves or initializes the loop guard for the active session.
    Automatically resolves session_id from ContextVar if None is supplied.
    """
    if not session_id:
        try:
            from rag_engine import get_current_session_id
            session_id = get_current_session_id()
        except ImportError:
            session_id = None

    if not session_id:
        session_id = "default_session"

    if session_id not in _session_guards:
        _session_guards[session_id] = SessionLoopGuard(session_id)

    return _session_guards[session_id]


def reset_session_loop_guard(session_id: str) -> None:
    """Resets tracking for a specific session."""
    if session_id in _session_guards:
        _session_guards[session_id].reset()

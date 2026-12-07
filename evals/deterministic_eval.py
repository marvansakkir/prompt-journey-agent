"""
Deterministic and Heuristic Evaluators.
Runs fast, rule-based validations on session logs and ResearchBrief outputs.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from models import ResearchBrief


PROHIBITED_PHRASES = [
    "act like a specialized retrieval & research deep agent",
    "act like a specialized retrieval",
    "you are a deep agent",
    "you are an ai agent",
    "act like a deep agent",
    "as an ai agent",
    "as an ai language model",
    "you are a research agent",
    "act as a",
]

MANDATORY_TOPICS = [
    "Research Objective",
    "Hypotheses",
    "Key Assumptions",
    "Competitor Landscape",
    "Sources",
]


class CheckDetail(BaseModel):
    name: str
    passed: bool
    score: float = 1.0  # 1.0 for pass, 0.0 for fail
    message: str
    details: Optional[Dict[str, Any]] = None


class DeterministicEvalResult(BaseModel):
    benchmark_id: str
    passed_all: bool
    total_checks: int
    passed_checks: int
    score_percentage: float
    checks: List[CheckDetail] = Field(default_factory=list)


def run_deterministic_eval(
    benchmark_id: str,
    session_log: Dict[str, Any],
    brief: Optional[ResearchBrief] = None,
) -> DeterministicEvalResult:
    """Evaluates session log and final brief against deterministic invariant rules."""
    checks: List[CheckDetail] = []

    questions = session_log.get("questions_asked", [])
    topics = session_log.get("topics_presented", [])
    revisions = session_log.get("revisions_presented", [])

    # Check 1: Gatekeeper Question Count (3 to 5 questions)
    q_count = len(questions)
    q_passed = 3 <= q_count <= 5
    checks.append(
        CheckDetail(
            name="gatekeeper_question_count",
            passed=q_passed,
            score=1.0 if q_passed else 0.0,
            message=f"Agent asked {q_count} clarifying questions (expected between 3 and 5).",
            details={"questions_count": q_count, "min": 3, "max": 5},
        )
    )

    # Check 2: Question Options Format Compliance ('Custom answer')
    bad_options = []
    for idx, q in enumerate(questions):
        opts = [str(o).strip().lower() for o in q.get("options", [])]
        if not any("custom answer" in o for o in opts):
            bad_options.append(f"Question {idx+1}")
    opt_passed = len(bad_options) == 0
    checks.append(
        CheckDetail(
            name="custom_answer_option_compliance",
            passed=opt_passed,
            score=1.0 if opt_passed else 0.0,
            message="All questions include 'Custom answer' option." if opt_passed else f"Missing 'Custom answer' in: {', '.join(bad_options)}",
            details={"violating_questions": bad_options},
        )
    )

    # Check 3: Mandatory 5 Topics Presented in Sequence
    presented_topic_names = [t.get("topic_name", "") for t in topics]
    missing_topics = [mt for mt in MANDATORY_TOPICS if not any(mt.lower() in ptn.lower() for ptn in presented_topic_names)]
    topics_passed = len(missing_topics) == 0
    checks.append(
        CheckDetail(
            name="all_five_topics_confirmed",
            passed=topics_passed,
            score=1.0 if topics_passed else 0.0,
            message=f"All 5 confirmation topics presented." if topics_passed else f"Missing confirmation topics: {missing_topics}",
            details={"presented": presented_topic_names, "missing": missing_topics},
        )
    )

    # Check 4: Topic Revision Loop Handling
    # If the user requested a modification, verify that a revised topic was presented
    modifications_requested = session_log.get("modifications_requested", [])
    if modifications_requested:
        rev_passed = len(revisions) > 0 or any("[revision]" in str(t.get("topic_name", "")).lower() or "[revision]" in str(t.get("content", "")).lower() for t in topics)
        checks.append(
            CheckDetail(
                name="topic_revision_loop_handling",
                passed=rev_passed,
                score=1.0 if rev_passed else 0.0,
                message=f"Revision loop executed for requested modifications ({len(modifications_requested)} requested)." if rev_passed else "User requested modification but revision loop was not triggered.",
                details={"modifications_requested": modifications_requested, "revisions_count": len(revisions)},
            )
        )

    # Check 5: Prohibited Meta-Instructions in Final Prompt
    prompt_text = (brief.research_prompt if brief else "").lower()
    found_banned = [p for p in PROHIBITED_PHRASES if p in prompt_text]
    banned_passed = len(found_banned) == 0 and (brief is not None)
    checks.append(
        CheckDetail(
            name="prohibited_phrases_filter",
            passed=banned_passed,
            score=1.0 if banned_passed else 0.0,
            message="No prohibited meta-prompt instructions found." if banned_passed else f"Found prohibited phrases in brief: {found_banned}",
            details={"prohibited_found": found_banned},
        )
    )

    # Check 6: Output Schema & Completeness
    schema_passed = (
        brief is not None
        and bool(brief.project_title and brief.project_title.strip())
        and bool(brief.research_prompt and len(brief.research_prompt.strip()) >= 200)
    )
    checks.append(
        CheckDetail(
            name="research_brief_schema_validity",
            passed=schema_passed,
            score=1.0 if schema_passed else 0.0,
            message=f"Valid ResearchBrief generated (Title: {len(brief.project_title) if brief else 0} chars, Prompt: {len(brief.research_prompt) if brief else 0} chars)." if schema_passed else "Invalid or empty ResearchBrief.",
            details={"has_brief": brief is not None, "prompt_length": len(brief.research_prompt) if brief else 0},
        )
    )

    total_checks = len(checks)
    passed_checks = sum(1 for c in checks if c.passed)
    score_pct = round((passed_checks / total_checks) * 100, 1)

    return DeterministicEvalResult(
        benchmark_id=benchmark_id,
        passed_all=(passed_checks == total_checks),
        total_checks=total_checks,
        passed_checks=passed_checks,
        score_percentage=score_pct,
        checks=checks,
    )

"""
Unit tests for Loop Engineering Phase 5: Guardrails & Circuit Breakers.
========================================================================
Verifies:
1. Hard QA question cap (max 5 questions)
2. Question stagnation / semantic duplicate detection
3. Hard topic revision cap (max 2 revisions per topic)
4. Session turn limits and diagnostic metrics
5. ask_user_question and confirm_topic tool integration
"""

import unittest
from circuit_breaker import (
    SessionLoopGuard,
    CircuitBreakerConfig,
    get_session_loop_guard,
    reset_session_loop_guard,
)
from agent import ask_user_question, confirm_topic
from rag_engine import set_current_session_id


class TestCircuitBreakerGuardrails(unittest.TestCase):
    """Test suite for circuit breaker and guardrail mechanics."""

    def setUp(self):
        self.session_id = "test_cb_session_001"
        self.guard = SessionLoopGuard(self.session_id)
        set_current_session_id(self.session_id)
        reset_session_loop_guard(self.session_id)

    def test_qa_question_cap(self):
        """Verifies that the hard question cap blocks after 5 questions."""
        distinct_questions = [
            "What specific target demographic segment are you planning to reach?",
            "What is your target pricing model and monthly subscription tier?",
            "Who are your direct software competitors currently operating in this space?",
            "What go-to-market channels will you prioritize for initial user acquisition?",
            "What are your timeline constraints and allocated budget for this project?",
        ]
        for i, q in enumerate(distinct_questions):
            allowed, reason = self.guard.check_ask_question(q)
            self.assertTrue(allowed, f"Question {i+1} should be permitted")
            self.guard.record_question(q)

        # 6th question must be blocked by circuit breaker
        sixth_q = "What geographic regions outside North America are you considering?"
        allowed, reason = self.guard.check_ask_question(sixth_q)
        self.assertFalse(allowed)
        self.assertIn("Maximum QA question limit", reason)

    def test_question_stagnation_detection(self):
        """Verifies that repetitive or near-duplicate questions trigger stagnation detection."""
        original_q = "What is your target pricing model and monthly subscription tier?"
        allowed, _ = self.guard.check_ask_question(original_q)
        self.assertTrue(allowed)
        self.guard.record_question(original_q)

        # Attempt to ask almost identical question
        duplicate_q = "What is your target pricing model and monthly subscription tiers?"
        allowed, reason = self.guard.check_ask_question(duplicate_q)
        self.assertFalse(allowed)
        self.assertIn("Question stagnation detected", reason)
        self.assertEqual(len(self.guard.stagnation_incidents), 1)

    def test_different_questions_allowed(self):
        """Verifies that distinct questions across different dimensions pass without stagnation."""
        q1 = "What specific target demographic segment are you planning to reach?"
        allowed1, _ = self.guard.check_ask_question(q1)
        self.assertTrue(allowed1)
        self.guard.record_question(q1)

        q2 = "Who are your direct software competitors currently operating in this space?"
        allowed2, _ = self.guard.check_ask_question(q2)
        self.assertTrue(allowed2)
        self.guard.record_question(q2)

        self.assertEqual(len(self.guard.stagnation_incidents), 0)

    def test_topic_revision_cap(self):
        """Verifies that topic revision cap blocks after 2 revisions per topic."""
        topic = "Competitor Landscape"

        # Initial presentation
        allowed, _ = self.guard.check_topic_confirmation(topic, "Draft content")
        self.assertTrue(allowed)
        self.guard.record_topic(topic, "Draft content")

        # Revision 1
        allowed, _ = self.guard.check_topic_confirmation(f"{topic} [Revision 1]", "Revised content 1")
        self.assertTrue(allowed)
        self.guard.record_topic(f"{topic} [Revision 1]", "Revised content 1")

        # Revision 2
        allowed, _ = self.guard.check_topic_confirmation(f"{topic} [Revision 2]", "Revised content 2")
        self.assertTrue(allowed)
        self.guard.record_topic(f"{topic} [Revision 2]", "Revised content 2")

        # Revision 3 must be blocked by circuit breaker
        allowed, reason = self.guard.check_topic_confirmation(f"{topic} [Revision 3]", "Revised content 3")
        self.assertFalse(allowed)
        self.assertIn("Maximum revisions", reason)

    def test_ask_user_question_tool_circuit_breaker_integration(self):
        """Verifies that ask_user_question tool returns circuit breaker warning when cap is hit."""
        sess_id = "test_tool_integration_sess"
        set_current_session_id(sess_id)
        guard = get_session_loop_guard(sess_id)
        guard.reset()

        # Simulate 5 prior questions
        for i in range(5):
            guard.record_question(f"Unique question {i}")

        # Calling tool now should return CIRCUIT BREAKER TRIGGERED
        tool_resp = ask_user_question("Another question about pricing?", ["Option A", "Custom answer"])
        self.assertIn("[CIRCUIT BREAKER TRIGGERED]", tool_resp)
        self.assertIn("LOCKED", tool_resp)
        self.assertIn("confirm_topic", tool_resp)

    def test_confirm_topic_tool_circuit_breaker_integration(self):
        """Verifies that confirm_topic tool returns circuit breaker warning when revisions are maxed."""
        sess_id = "test_topic_tool_sess"
        set_current_session_id(sess_id)
        guard = get_session_loop_guard(sess_id)
        guard.reset()

        topic = "Research Objective"
        # Simulate 2 prior revisions
        guard.record_topic(f"{topic} [Revision 1]", "Content 1")
        guard.record_topic(f"{topic} [Revision 2]", "Content 2")

        # 3rd revision should return CIRCUIT BREAKER TRIGGERED
        tool_resp = confirm_topic(f"{topic} [Revision 3]", "Content 3")
        self.assertIn("[CIRCUIT BREAKER TRIGGERED]", tool_resp)
        self.assertIn("finalized", tool_resp)


if __name__ == "__main__":
    unittest.main()

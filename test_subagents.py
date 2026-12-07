"""
Unit tests for dynamic sub-agent delegation.
Validates sub-agent creation, tool assignments, orchestrator integration, and conditional delegation logic.
"""

import os
import unittest
from dotenv import load_dotenv

load_dotenv()

from sub_agents import (
    create_document_analyst_subagent,
    create_web_researcher_subagent,
    create_qa_specialist_subagent,
    get_default_subagents,
)
from agent import create_prompt_journey_agent, internet_search, search_uploaded_document


class TestDynamicSubagents(unittest.TestCase):
    """Verifies subagent specs and tools."""

    def setUp(self):
        self.model = os.getenv("AGENT_MODEL", "google_genai:gemini-3.5-flash-lite")

    def test_document_analyst_subagent_spec(self):
        agent_spec = create_document_analyst_subagent(self.model)
        self.assertEqual(agent_spec["name"], "document_analyst")
        self.assertIn("search_uploaded_document", [t.__name__ for t in agent_spec["tools"]])
        self.assertIn("RAG vector search", agent_spec["description"])

    def test_web_researcher_subagent_spec(self):
        agent_spec = create_web_researcher_subagent(self.model)
        self.assertEqual(agent_spec["name"], "web_researcher")
        self.assertIn("internet_search", [t.__name__ for t in agent_spec["tools"]])
        self.assertIn("competitor", agent_spec["description"].lower())

    def test_qa_specialist_subagent_spec(self):
        agent_spec = create_qa_specialist_subagent(self.model)
        self.assertEqual(agent_spec["name"], "qa_specialist")
        self.assertEqual(len(agent_spec["tools"]), 0)
        self.assertIn("8 marketing dimensions", agent_spec["description"])

    def test_get_default_subagents_list(self):
        subagents = get_default_subagents(self.model)
        names = [s["name"] for s in subagents]
        self.assertIn("document_analyst", names)
        self.assertIn("web_researcher", names)
        self.assertIn("qa_specialist", names)
        self.assertEqual(len(subagents), 3)

    def test_orchestrator_initialization_with_subagents(self):
        agent = create_prompt_journey_agent(enable_subagents=True)
        self.assertIsNotNone(agent)

    def test_orchestrator_initialization_without_subagents(self):
        agent = create_prompt_journey_agent(enable_subagents=False)
        self.assertIsNotNone(agent)

    def test_loop_engineering_specs(self):
        """Verifies loop engineering gatekeeper schemas and prompts."""
        from models import QAEvaluationSignal, BriefEvaluationResult
        signal = QAEvaluationSignal(
            questions_asked_so_far=3,
            completeness_score=0.92,
            can_proceed_to_stage_2=True,
            missing_dimensions=[],
        )
        self.assertTrue(signal.can_proceed_to_stage_2)
        self.assertEqual(signal.questions_asked_so_far, 3)

        brief_eval = BriefEvaluationResult(
            passes_rubric=True,
            quality_score=90,
            has_prohibited_phrases=False,
            covered_topics=["Research Objective", "Hypotheses", "Key Assumptions", "Competitor Landscape", "Sources"],
        )
        self.assertTrue(brief_eval.passes_rubric)
        self.assertFalse(brief_eval.has_prohibited_phrases)

        # Check QA specialist prompt includes gatekeeper rules
        qa_spec = create_qa_specialist_subagent(self.model)
        self.assertIn("LOOP GATEKEEPER RULES", qa_spec["system_prompt"])
        self.assertIn("can_proceed_to_stage_2", qa_spec["system_prompt"])

        # Check Web researcher includes refinement loop
        web_spec = create_web_researcher_subagent(self.model)
        self.assertIn("Search-Refinement Loop", web_spec["system_prompt"])


if __name__ == "__main__":
    unittest.main()

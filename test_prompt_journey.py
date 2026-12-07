"""
Test suite for Prompt Journey Deep Agent Context Collection and Confirmation Stages.
Verifies model schema parsing, tool initialization, and agent output formatting.
"""
import os
import unittest
from dotenv import load_dotenv

from models import ExtractedContext, GapAnalysisResult, ClarifyingQuestion, QAResult, ConfirmationTopic, ResearchBrief
from agent import create_prompt_journey_agent, internet_search, ask_user_question, confirm_topic
from run_agent import format_research_brief

load_dotenv()


class TestModels(unittest.TestCase):
    """Test Pydantic data structures for Context Collection & Confirmation Stage."""

    def test_extracted_context_creation(self):
        ctx = ExtractedContext(
            product_or_service="SaaS PM Tool",
            target_audience="Dev Teams",
            primary_objective="Competitor Analysis",
            geographical_scope="US",
            competitors_mentioned=["Jira", "Asana"],
            industry_vertical="Software"
        )
        self.assertEqual(ctx.product_or_service, "SaaS PM Tool")
        self.assertEqual(len(ctx.competitors_mentioned), 2)

    def test_clarifying_question_with_options(self):
        q = ClarifyingQuestion(
            id="q1",
            dimension="target_audience",
            question="What is your target audience?",
            why_needed="To define market segment",
            options=["B2B SaaS Mid-Market", "B2C Consumer", "Enterprise", "Custom answer"]
        )
        self.assertEqual(len(q.options), 4)
        self.assertIn("Custom answer", q.options)

    def test_confirmation_topic_creation(self):
        topic = ConfirmationTopic(
            topic_name="Research Objective",
            generated_content="Evaluate competitive positioning in North America."
        )
        self.assertEqual(topic.topic_name, "Research Objective")

    def test_research_brief_creation(self):
        brief = ResearchBrief(
            project_title="AI Marketing Assistant Market Brief",
            research_prompt="Conduct detailed market research evaluating B2B SaaS pricing, competitor positioning against Jira and Monday.com, and growth channels in North America."
        )
        self.assertEqual(brief.project_title, "AI Marketing Assistant Market Brief")
        self.assertNotIn("Act like a specialized Retrieval & Research Deep Agent", brief.research_prompt)


class TestTools(unittest.TestCase):
    """Test Tavily search, ask_user_question, and confirm_topic tools."""

    def test_ask_user_question_tool(self):
        question = "What is your target region?"
        options = ["North America", "Europe", "Global", "Custom answer"]
        res = ask_user_question(question, options)
        self.assertIn("Clarifying Question:", res)
        self.assertIn("What is your target region?", res)
        self.assertIn("a) North America", res)
        self.assertIn("d) Custom answer", res)

    def test_confirm_topic_tool(self):
        res = confirm_topic("Research Objective", "Evaluate market size for SaaS PM tool.")
        self.assertIn("Confirmation Request for [Research Objective]:", res)
        self.assertIn("a) Confirm as written", res)
        self.assertIn("b) Modify (provide custom modifications)", res)

    def test_internet_search_tool_fallback(self):
        res = internet_search("test query")
        self.assertIsInstance(res, str)


class TestOutputFormatting(unittest.TestCase):
    """Test output formatting for final Research Brief prompt handoff."""

    def test_format_research_brief_displays_only_prompt(self):
        brief = ResearchBrief(
            project_title="B2B SAAS AI WORKFLOW ASSISTANT",
            research_prompt="Conduct market research for an AI workflow tool targeting remote B2B software teams in North America..."
        )
        formatted = format_research_brief(brief)
        self.assertIn("FINAL RESEARCH BRIEF (PROMPT FOR RETRIEVAL & RESEARCH AGENT)", formatted)
        self.assertIn("Conduct market research for an AI workflow tool", formatted)
        # Verify that topic list blocks are NOT displayed
        self.assertNotIn("[CONFIRMED RESEARCH TOPICS]", formatted)
        self.assertNotIn("1. Research Objective:", formatted)


class TestAgentInstantiation(unittest.TestCase):
    """Test agent compilation and configuration."""

    def test_create_agent(self):
        agent = create_prompt_journey_agent()
        self.assertIsNotNone(agent)


if __name__ == "__main__":
    unittest.main()

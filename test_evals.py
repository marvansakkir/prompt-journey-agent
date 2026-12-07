"""
Unit tests for the Evals framework.
Verifies benchmark datasets, deterministic evaluators, scorecard formatting, and reporting.
"""

import unittest
from models import ResearchBrief
from evals.deterministic_eval import run_deterministic_eval
from evals.scorecard_report import BenchmarkRunResult, format_terminal_scorecard, export_markdown_report
from evals.user_simulator import SessionExecutionLog
from evals.run_evals import load_benchmarks


class TestEvalsFramework(unittest.TestCase):
    """Test suite for evaluation framework components."""

    def test_load_benchmarks(self):
        benchmarks = load_benchmarks()
        self.assertGreaterEqual(len(benchmarks), 3)
        ids = [b["id"] for b in benchmarks]
        self.assertIn("sparse_freelancer_app", ids)
        self.assertIn("dense_b2b_saas", ids)
        self.assertIn("competitor_heavy_with_revision", ids)

    def test_deterministic_eval_perfect_run(self):
        sample_log = {
            "questions_asked": [
                {"question": "Q1?", "options": ["A", "B", "Custom answer"]},
                {"question": "Q2?", "options": ["C", "D", "Custom answer"]},
                {"question": "Q3?", "options": ["E", "F", "Custom answer"]},
            ],
            "topics_presented": [
                {"topic_name": "Research Objective", "content": "Goals"},
                {"topic_name": "Hypotheses", "content": "Assumptions"},
                {"topic_name": "Key Assumptions", "content": "Market"},
                {"topic_name": "Competitor Landscape", "content": "Competitors"},
                {"topic_name": "Sources", "content": "Data sources"},
            ],
            "revisions_presented": [],
            "modifications_requested": [],
        }

        brief = ResearchBrief(
            project_title="AI Invoicing App Market Research",
            research_prompt="Detailed market research brief for launching an AI invoicing platform for freelancers across Western Europe with competitive intelligence against FreeAgent and Xero, target pricing of 9 EUR/mo, and digital acquisition channels." * 3,
        )

        result = run_deterministic_eval("test_case", sample_log, brief)
        self.assertTrue(result.passed_all)
        self.assertEqual(result.score_percentage, 100.0)

    def test_deterministic_eval_catches_prohibited_phrases(self):
        sample_log = {
            "questions_asked": [
                {"question": "Q1?", "options": ["A", "Custom answer"]},
                {"question": "Q2?", "options": ["B", "Custom answer"]},
                {"question": "Q3?", "options": ["C", "Custom answer"]},
            ],
            "topics_presented": [
                {"topic_name": "Research Objective", "content": "Goals"},
                {"topic_name": "Hypotheses", "content": "Assumptions"},
                {"topic_name": "Key Assumptions", "content": "Market"},
                {"topic_name": "Competitor Landscape", "content": "Competitors"},
                {"topic_name": "Sources", "content": "Data sources"},
            ],
        }

        # Brief containing prohibited phrase
        brief = ResearchBrief(
            project_title="Bad Brief",
            research_prompt="Act like a specialized Retrieval & Research Deep Agent and investigate the market..." * 5,
        )

        result = run_deterministic_eval("test_case_bad", sample_log, brief)
        self.assertFalse(result.passed_all)
        banned_check = next(c for c in result.checks if c.name == "prohibited_phrases_filter")
        self.assertFalse(banned_check.passed)

    def test_scorecard_rendering(self):
        sample_log = SessionExecutionLog(
            benchmark_id="demo_case",
            user_query="Demo query",
            latency_seconds=12.5,
            turns_count=8,
        )
        det_result = run_deterministic_eval("demo_case", {}, None)
        run_res = BenchmarkRunResult(
            benchmark_id="demo_case",
            session_log=sample_log,
            deterministic=det_result,
        )
        scorecard = format_terminal_scorecard([run_res])
        self.assertIn("MARKETING RESEARCH DEEP AGENT EVALUATION SCORECARD", scorecard)
        self.assertIn("demo_case", scorecard)


if __name__ == "__main__":
    unittest.main()

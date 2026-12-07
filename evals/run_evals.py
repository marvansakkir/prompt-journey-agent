"""
CLI Runner for Marketing Research Deep Agent Evaluations.
Executes benchmark test cases, runs deterministic checks and LLM-as-a-judge scoring,
and generates formatted scorecards and Markdown reports.
"""

import os
import sys
import json
import argparse
from typing import List, Dict, Any
from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

from evals.user_simulator import run_simulated_session
from evals.deterministic_eval import run_deterministic_eval
from evals.llm_judge import run_llm_judge_eval
from evals.scorecard_report import (
    BenchmarkRunResult,
    format_terminal_scorecard,
    export_markdown_report,
    log_scores_to_langfuse,
)


def load_benchmarks(benchmarks_file: str = None) -> List[Dict[str, Any]]:
    """Loads benchmark test cases from JSON file."""
    if benchmarks_file is None:
        benchmarks_file = os.path.join(os.path.dirname(__file__), "benchmarks.json")

    with open(benchmarks_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("benchmarks", [])


def execute_evaluation(
    benchmark_id: str = "all",
    deterministic_only: bool = False,
    judge_model: str = "gemini-3.5-flash-lite",
    report_file: str = "eval_report.md",
    enable_langfuse: bool = True,
) -> List[BenchmarkRunResult]:
    """Runs complete evaluation pipeline across selected benchmarks."""
    benchmarks = load_benchmarks()
    if benchmark_id != "all":
        benchmarks = [b for b in benchmarks if b["id"] == benchmark_id]
        if not benchmarks:
            print(f"Error: Benchmark with ID '{benchmark_id}' not found.")
            return []

    print("\n" + "=" * 80)
    print("           STARTING MARKETING RESEARCH AGENT EVALUATIONS")
    print(f"  Benchmark Count: {len(benchmarks)}")
    print(f"  Deterministic Checks: Enabled")
    print(f"  LLM Judge: {'Disabled (--deterministic-only)' if deterministic_only else f'Enabled ({judge_model})'}")
    print("=" * 80 + "\n")

    results: List[BenchmarkRunResult] = []

    for idx, b_case in enumerate(benchmarks, 1):
        b_id = b_case["id"]
        b_name = b_case.get("name", b_id)
        print(f"[{idx}/{len(benchmarks)}] Executing Benchmark: {b_name} ({b_id})...")

        # 1. Simulate interactive user session
        session_log = run_simulated_session(benchmark_case=b_case)
        print(f"     Session completed in {session_log.latency_seconds}s across {session_log.turns_count} turns.")
        if not session_log.success:
            print(f"     [Warning]: Session encountered error: {session_log.error}")

        # 2. Run deterministic evaluators
        det_result = run_deterministic_eval(
            benchmark_id=b_id,
            session_log=session_log.model_dump(),
            brief=session_log.structured_brief,
        )
        print(f"     Deterministic score: {det_result.score_percentage}% ({det_result.passed_checks}/{det_result.total_checks} passed)")

        # 3. Run LLM Judge if enabled
        judge_result = None
        if not deterministic_only and session_log.structured_brief:
            try:
                print(f"     Invoking LLM Judge ({judge_model})...")
                judge_result = run_llm_judge_eval(
                    benchmark_id=b_id,
                    user_query=b_case["user_query"],
                    session_log=session_log.model_dump(),
                    brief=session_log.structured_brief,
                    judge_model=judge_model,
                )
                print(f"     Judge composite score: {judge_result.composite_score_pct}% ({'PASS' if judge_result.passed else 'FAIL'})")
            except Exception as e:
                print(f"     [Judge Error]: Failed to run judge evaluation: {e}")

        run_res = BenchmarkRunResult(
            benchmark_id=b_id,
            session_log=session_log,
            deterministic=det_result,
            judge=judge_result,
        )
        results.append(run_res)

    # Render terminal scorecard
    scorecard_str = format_terminal_scorecard(results)
    print(scorecard_str)

    # Export report
    if report_file:
        saved_path = export_markdown_report(results, output_path=report_file)
        print(f"📄 Markdown evaluation report saved to: {saved_path}")

    # Log to Langfuse
    if enable_langfuse:
        uploaded = log_scores_to_langfuse(results)
        if uploaded:
            print("🚀 Evaluation metrics & traces logged to Langfuse successfully.")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run Marketing Research Agent Evaluations")
    parser.add_argument(
        "--benchmark",
        "-b",
        type=str,
        default="all",
        help="Benchmark ID to run (or 'all' for complete suite)",
    )
    parser.add_argument(
        "--deterministic-only",
        action="store_true",
        help="Skip LLM Judge and run only deterministic heuristic checks",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gemini-3.5-flash-lite",
        help="Model to use for LLM-as-a-judge scoring",
    )
    parser.add_argument(
        "--report",
        "-r",
        type=str,
        default="eval_report.md",
        help="Path to export Markdown report",
    )
    parser.add_argument(
        "--no-langfuse",
        action="store_true",
        help="Disable uploading scores to Langfuse",
    )

    args = parser.parse_args()

    execute_evaluation(
        benchmark_id=args.benchmark,
        deterministic_only=args.deterministic_only,
        judge_model=args.judge_model,
        report_file=args.report,
        enable_langfuse=not args.no_langfuse,
    )


if __name__ == "__main__":
    main()

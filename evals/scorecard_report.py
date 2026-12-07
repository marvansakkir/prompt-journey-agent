"""
Scorecard Reporting and Observability Exporter.
Formats terminal scorecards, generates Markdown reports, and logs evaluation metrics to Langfuse.
"""

import os
import json
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from evals.user_simulator import SessionExecutionLog
from evals.deterministic_eval import DeterministicEvalResult
from evals.llm_judge import JudgeEvalResult


class BenchmarkRunResult(BaseModel):
    benchmark_id: str
    session_log: SessionExecutionLog
    deterministic: DeterministicEvalResult
    judge: Optional[JudgeEvalResult] = None


def format_terminal_scorecard(results: List[BenchmarkRunResult]) -> str:
    """Renders a clean, professional ASCII scorecard in the terminal."""
    lines = []
    lines.append("\n" + "=" * 84)
    lines.append("              MARKETING RESEARCH DEEP AGENT EVALUATION SCORECARD")
    lines.append("=" * 84)

    total_runs = len(results)
    det_passed = sum(1 for r in results if r.deterministic.passed_all)
    judge_passed = sum(1 for r in results if r.judge and r.judge.passed)
    avg_latency = sum(r.session_log.latency_seconds for r in results) / total_runs if total_runs else 0

    lines.append(f"TOTAL CASES: {total_runs} | DETERMINISTIC PASS: {det_passed}/{total_runs} | AVG LATENCY: {avg_latency:.1f}s")
    lines.append("-" * 84)

    for r in results:
        b_id = r.benchmark_id
        det = r.deterministic
        s_log = r.session_log
        judge = r.judge

        lines.append(f"\n▶ BENCHMARK: {b_id}")
        lines.append(f"  Status: {'SUCCESS' if s_log.success else 'FAILED'} (Turns: {s_log.turns_count}, Latency: {s_log.latency_seconds}s)")
        
        # Deterministic summary
        det_status = "PASS" if det.passed_all else "FAIL"
        lines.append(f"  [Deterministic Checks] {det_status} ({det.passed_checks}/{det.total_checks} passed - {det.score_percentage}%)")
        for c in det.checks:
            mark = "✓" if c.passed else "✗"
            lines.append(f"    {mark} {c.name:<34} : {c.message}")

        # Judge summary
        if judge:
            j_status = "PASS" if judge.passed else "FAIL"
            lines.append(f"  [LLM-as-a-Judge Scores] {j_status} (Composite: {judge.composite_score_pct}%) [Model: {judge.judge_model}]")
            for metric, val in judge.scores.items():
                bar = "█" * int(val * 2) + "░" * (10 - int(val * 2))
                lines.append(f"    • {metric:<30} : {val:.1f}/5.0  [{bar}]")
            lines.append(f"    Feedback: {judge.overall_rationale}")

        lines.append("-" * 84)

    lines.append("=" * 84 + "\n")
    return "\n".join(lines)


def export_markdown_report(results: List[BenchmarkRunResult], output_path: str = "eval_report.md") -> str:
    """Exports structured results as a Markdown document."""
    md = []
    md.append("# 📊 Agent Evaluation Report\n")
    md.append(f"**Total Benchmarks Evaluated**: {len(results)}  \n")
    
    for r in results:
        md.append(f"## Case: `{r.benchmark_id}`\n")
        md.append(f"- **Execution**: {'✅ Success' if r.session_log.success else '❌ Failed'} ({r.session_log.latency_seconds}s, {r.session_log.turns_count} turns)")
        md.append(f"- **Deterministic Score**: {r.deterministic.score_percentage}% ({r.deterministic.passed_checks}/{r.deterministic.total_checks} checks passed)")
        
        md.append("\n### Deterministic Checks\n")
        md.append("| Check | Status | Details |")
        md.append("|---|---|---|")
        for c in r.deterministic.checks:
            md.append(f"| `{c.name}` | {'✅' if c.passed else '❌'} | {c.message} |")

        if r.judge:
            md.append(f"\n### LLM Judge Quality Scores ({r.judge.composite_score_pct}% Overall)\n")
            md.append("| Metric | Score (1-5) |")
            md.append("|---|---|")
            for m, s in r.judge.scores.items():
                md.append(f"| {m.replace('_', ' ').title()} | **{s:.1f}** / 5.0 |")
            md.append(f"\n> **Judge Assessment**: {r.judge.overall_rationale}\n")

        if r.session_log.structured_brief:
            brief = r.session_log.structured_brief
            md.append("\n### Final Generated ResearchBrief\n")
            md.append(f"**Project Title**: {brief.project_title}\n\n```text\n{brief.research_prompt}\n```\n")

        md.append("\n---\n")

    content = "\n".join(md)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    return output_path


def log_scores_to_langfuse(results: List[BenchmarkRunResult]) -> bool:
    """Uploads evaluation scores to Langfuse cloud if API keys are set."""
    pub_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sec_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not pub_key or not sec_key:
        return False

    try:
        from langfuse import Langfuse
        host = os.getenv("LANGFUSE_HOST", os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"))
        langfuse_client = Langfuse(public_key=pub_key, secret_key=sec_key, host=host)

        for r in results:
            trace_id = f"eval_{r.benchmark_id}"
            # Create a trace for this evaluation run
            trace = langfuse_client.trace(
                name=f"eval_{r.benchmark_id}",
                id=trace_id,
                input=r.session_log.user_query,
                output=r.session_log.structured_brief.model_dump() if r.session_log.structured_brief else None,
                metadata={"latency": r.session_log.latency_seconds, "turns": r.session_log.turns_count},
            )

            # Log deterministic score
            trace.score(name="deterministic_score_pct", value=r.deterministic.score_percentage)

            # Log judge scores if available
            if r.judge:
                trace.score(name="judge_composite_pct", value=r.judge.composite_score_pct)
                for metric, val in r.judge.scores.items():
                    trace.score(name=f"judge_{metric}", value=val)

        langfuse_client.flush()
        return True
    except Exception as e:
        print(f"[Langfuse Logging Warning]: Failed to upload scores ({e})")
        return False

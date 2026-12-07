"""
Evals Package for Marketing Research Deep Agent System.
Provides deterministic heuristic checks, LLM-as-a-judge rubrics, benchmark datasets,
user simulation harnesses, and scorecard reporting.
"""

from evals.deterministic_eval import run_deterministic_eval, DeterministicEvalResult
from evals.llm_judge import run_llm_judge_eval, JudgeEvalResult

__all__ = [
    "run_deterministic_eval",
    "DeterministicEvalResult",
    "run_llm_judge_eval",
    "JudgeEvalResult",
]

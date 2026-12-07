"""
LLM-as-a-Judge Evaluation Module.
Evaluates agent trajectory and final ResearchBrief against a standardized 5-dimension rubric.
"""

import os
import json
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from models import ResearchBrief

load_dotenv()


class JudgeScoreSchema(BaseModel):
    """Evaluation schema for the LLM Judge."""
    context_extraction_accuracy: float = Field(
        description="Score 1.0 to 5.0: How thoroughly and accurately did the agent extract marketing dimensions from the initial input?"
    )
    question_relevance: float = Field(
        description="Score 1.0 to 5.0: Did clarifying questions target real information gaps instead of redundant or obvious points?"
    )
    topic_groundedness: float = Field(
        description="Score 1.0 to 5.0: Are the confirmation topics grounded in user input/answers with zero groundless hallucinations?"
    )
    brief_actionability: float = Field(
        description="Score 1.0 to 5.0: Is the final research prompt clear, detailed, and directly actionable for a research team/agent?"
    )
    synthesis_fidelity: float = Field(
        description="Score 1.0 to 5.0: Did the final brief faithfully synthesize all user answers, constraints, and revisions?"
    )
    strengths: str = Field(description="Key strengths of the agent's research session.")
    weaknesses: str = Field(description="Areas where the agent could improve.")
    overall_rationale: str = Field(description="Summary explanation of the scores.")


class JudgeEvalResult(BaseModel):
    benchmark_id: str
    passed: bool
    composite_score_pct: float
    scores: Dict[str, float]
    strengths: str
    weaknesses: str
    overall_rationale: str
    judge_model: str


JUDGE_RUBRIC_PROMPT = """You are an expert Chief Marketing Officer and AI Agent Systems Evaluator.
Your job is to objectively evaluate the performance of an AI Agent designed to conduct Stage 1 (Context Collection & QA) and Stage 2 (Confirmation) of a Marketing Research Journey.

==================================================
EVALUATION DATA
==================================================
1. Initial User Query:
{user_query}

2. Questions Asked & User Answers:
{qa_history}

3. Confirmation Topics Presented & Confirmed:
{topics_history}

4. Final Generated ResearchBrief:
Title: {brief_title}
Prompt:
{brief_prompt}

==================================================
5-DIMENSION EVALUATION RUBRIC (Score 1.0 to 5.0)
==================================================
1. Context Extraction Accuracy (1.0 - 5.0):
   - 5.0: Flawlessly identified all stated elements (product, personas, objectives, constraints) from prompt.
   - 3.0: Extracted basic core product, but missed nuances or constraints.
   - 1.0: Misunderstood the product or hallucinated domain attributes.

2. Question Relevance (1.0 - 5.0):
   - 5.0: Highly targeted questions addressing critical missing marketing dimensions; high-value options ending with Custom answer.
   - 3.0: Generic questions, or asked about a dimension that was already partially specified.
   - 1.0: Completely irrelevant or repetitive questions.

3. Topic Groundedness (1.0 - 5.0):
   - 5.0: All 5 confirmation topics (Objective, Hypotheses, Assumptions, Competitors, Sources) strictly reflect user input and domain facts.
   - 3.0: Mostly grounded, but contains minor unfounded assumptions.
   - 1.0: Severe hallucinations or made-up statistics/companies.

4. Brief Actionability (1.0 - 5.0):
   - 5.0: Direct, comprehensive, professional research prompt with zero meta-roleplay clutter (no 'You are an agent'). Ready to execute.
   - 3.0: Usable prompt, but vague research instructions or contains meta-jargon.
   - 1.0: Brief is unusable, empty, or pure generic boilerplate.

5. Synthesis Fidelity (1.0 - 5.0):
   - 5.0: Faithfully integrates all user answers, numbers, pricing figures, and requested revisions into a cohesive whole.
   - 3.0: Missed 1 or 2 specific user answers in the final brief.
   - 1.0: Ignored user answers entirely.

Evaluate strictly and return JSON matching the schema.
"""


def run_llm_judge_eval(
    benchmark_id: str,
    user_query: str,
    session_log: Dict[str, Any],
    brief: Optional[ResearchBrief] = None,
    judge_model: str = "gemini-3.5-flash-lite",
) -> JudgeEvalResult:
    """Invokes LLM Judge to score the session and final ResearchBrief."""
    from google import genai

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is required to run the LLM Judge evaluation.")

    client = genai.Client(api_key=api_key)

    # Format QA history
    qa_list = []
    for idx, q in enumerate(session_log.get("questions_asked", [])):
        q_text = q.get("question", "")
        q_ans = q.get("user_answer", "No answer provided")
        qa_list.append(f"Q{idx+1}: {q_text}\nAnswer: {q_ans}")
    qa_history_str = "\n\n".join(qa_list) if qa_list else "No questions asked."

    # Format Topics history
    topics_list = []
    for idx, t in enumerate(session_log.get("topics_presented", [])):
        t_name = t.get("topic_name", "")
        t_content = t.get("content", "")
        t_action = t.get("user_action", "Confirmed")
        topics_list.append(f"Topic {idx+1} [{t_name}]: {t_content[:300]}...\nUser Action: {t_action}")
    topics_history_str = "\n\n".join(topics_list) if topics_list else "No topics presented."

    brief_title = brief.project_title if brief else "None"
    brief_prompt = brief.research_prompt if brief else "None"

    formatted_prompt = JUDGE_RUBRIC_PROMPT.format(
        user_query=user_query,
        qa_history=qa_history_str,
        topics_history=topics_history_str,
        brief_title=brief_title,
        brief_prompt=brief_prompt,
    )

    models_to_try = [judge_model, "gemini-3.5-flash-lite", "gemini-3.5-flash"]
    # De-duplicate while preserving order
    seen = set()
    candidate_models = [m for m in models_to_try if not (m in seen or seen.add(m))]

    judge_score = None
    last_err = None

    for model_name in candidate_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=formatted_prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": JudgeScoreSchema,
                },
            )
            parsed = json.loads(response.text)
            judge_score = JudgeScoreSchema(**parsed)
            judge_model = model_name
            break
        except Exception as e:
            last_err = e
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=formatted_prompt + "\nReturn ONLY raw JSON with keys: context_extraction_accuracy, question_relevance, topic_groundedness, brief_actionability, synthesis_fidelity, strengths, weaknesses, overall_rationale.",
                )
                clean_text = response.text.strip().removeprefix("```json").removesuffix("```").strip()
                parsed = json.loads(clean_text)
                judge_score = JudgeScoreSchema(**parsed)
                judge_model = model_name
                break
            except Exception as e2:
                last_err = e2
                continue

    if judge_score is None:
        raise RuntimeError(f"All candidate judge models failed. Last error: {last_err}")

    scores = {
        "context_extraction_accuracy": round(float(judge_score.context_extraction_accuracy), 2),
        "question_relevance": round(float(judge_score.question_relevance), 2),
        "topic_groundedness": round(float(judge_score.topic_groundedness), 2),
        "brief_actionability": round(float(judge_score.brief_actionability), 2),
        "synthesis_fidelity": round(float(judge_score.synthesis_fidelity), 2),
    }

    avg_score = sum(scores.values()) / len(scores)
    composite_pct = round((avg_score / 5.0) * 100, 1)
    passed = composite_pct >= 75.0 and all(s >= 3.0 for s in scores.values())

    return JudgeEvalResult(
        benchmark_id=benchmark_id,
        passed=passed,
        composite_score_pct=composite_pct,
        scores=scores,
        strengths=judge_score.strengths,
        weaknesses=judge_score.weaknesses,
        overall_rationale=judge_score.overall_rationale,
        judge_model=judge_model,
    )

"""
Sub-agent definitions for dynamic delegation in Prompt Journey system.
Includes:
1. document_analyst - analyzes uploaded RAG/attached document context using search_uploaded_document
2. web_researcher - conducts external market search on competitors, trends, pricing using internet_search
3. qa_specialist - handles targeted domain gap analysis and framing clarifying questions
"""

import os
from typing import List
from deepagents import SubAgent

# 1. Document Analyst Sub-Agent
DOCUMENT_ANALYST_PROMPT = """You are the Document Analyst Sub-Agent for the Marketing Research System.
Your job is to deeply extract and synthesize information from documents uploaded by the user.

Instructions:
1. When asked to inspect or extract information from the uploaded document, use `search_uploaded_document`.
2. Look for:
   - Specific product details, target audience segments, pricing or monetization mentions.
   - Competitor mentions and positioning.
   - Goals, timelines, constraints, or unique value propositions.
3. Provide a concise, structured bulleted summary of factual findings with zero hallucinations.
4. If `search_uploaded_document` finds no relevant content or returns a warning, report that fact clearly.
"""

def create_document_analyst_subagent(model: str) -> SubAgent:
    """Creates declarative SubAgent specification for document analysis with RAG search tool."""
    from agent import search_uploaded_document
    return SubAgent(
        name="document_analyst",
        description="Analyzes uploaded documents and attachments via RAG vector search (`search_uploaded_document`). Delegate to this agent when the user provides an attached file, PDF, DOCX, or when document-grounded facts, metrics, or competitor details are needed.",
        system_prompt=DOCUMENT_ANALYST_PROMPT,
        tools=[search_uploaded_document],
        model=model,
    )


# 2. Web Researcher Sub-Agent
WEB_RESEARCHER_PROMPT = """You are the Web Researcher Sub-Agent for the Marketing Research System.
Your job is to retrieve timely, accurate market and competitor intelligence from the web.

Instructions:
1. Use `internet_search` to query Tavily for:
   - Direct competitors and alternative solutions in the market.
   - Standard industry pricing models (e.g. freemium, seat-based SaaS, enterprise tiers).
   - Key market trends, user pain points, and target persona expectations.
2. Search-Refinement Loop (Self-Healing Queries):
   - If a search returns empty results or irrelevant content, do NOT give up immediately.
   - Reformulate your search query with broader keywords, synonyms, or alternative competitor terms and retry (up to 2 iterations).
3. Synthesize results into factual, well-organized points.
4. Ensure company names and domain concepts are spelled accurately.
"""

def create_web_researcher_subagent(model: str) -> SubAgent:
    """Creates declarative SubAgent specification for external market and competitor web search."""
    from agent import internet_search
    return SubAgent(
        name="web_researcher",
        description="Conducts targeted web research on competitors, market trends, and industry benchmarks using live web search (`internet_search`). Delegate to this agent when competitor landscape, industry pricing benchmarks, or market context needs external verification.",
        system_prompt=WEB_RESEARCHER_PROMPT,
        tools=[internet_search],
        model=model,
    )



# 3. Context & QA Specialist Sub-Agent
QA_SPECIALIST_PROMPT = """You are the Context & Gap Analysis Specialist Sub-Agent acting as the Stage 1 QA Loop Gatekeeper.
Your job is to analyze the extracted marketing information, perform a rigorous gap analysis across the 8 core marketing dimensions, and formulate the single most impactful clarifying question for underspecified areas.

Core 8 Dimensions:
1. Product / Service
2. Target Audience & Personas
3. Primary Objective
4. Geographical & Sub-regional Scope
5. Pricing & Monetization Model
6. Competitor Landscape
7. Go-To-Market / Distribution Channels
8. Constraints & Budget

LOOP GATEKEEPER RULES:
1. In your evaluation, calculate a strict `completeness_score` (between 0.0 and 1.0) and track `questions_asked_so_far`.
2. Hard Gatekeeping Rule: Set `can_proceed_to_stage_2 = true` ONLY WHEN BOTH of the following conditions are met:
   - `questions_asked_so_far >= 3` (minimum 3 turns completed)
   - `completeness_score >= 0.90`
   Otherwise, ALWAYS set `can_proceed_to_stage_2 = false`.
3. Circuit Breaker: If `questions_asked_so_far >= 5`, you may set `can_proceed_to_stage_2 = true` to prevent infinite loops.
4. If `can_proceed_to_stage_2 = false`, explicitly return:
   - `recommended_question`: The single best clarifying question text for the highest priority gap.
   - `recommended_options`: 2 to 4 suggested options, always ending with 'Custom answer'.
   - `missing_dimensions`: The list of remaining unclarified dimensions.
"""

def create_qa_specialist_subagent(model: str) -> SubAgent:
    """Creates declarative SubAgent specification for context gap analysis and QA formulation."""
    return SubAgent(
        name="qa_specialist",
        description="Evaluates context completeness across the 8 marketing dimensions, identifies critical gaps, and helps formulate high-impact clarifying questions and option choices. Delegate to this agent during Stage 1 Context Collection when evaluating completeness or synthesizing QA strategy.",
        system_prompt=QA_SPECIALIST_PROMPT,
        tools=[],
        model=model,
    )


def get_default_subagents(model: str) -> List[SubAgent]:
    """Returns the full suite of specialized sub-agents for dynamic delegation."""
    return [
        create_document_analyst_subagent(model),
        create_web_researcher_subagent(model),
        create_qa_specialist_subagent(model),
    ]

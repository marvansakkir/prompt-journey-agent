from typing import List, Optional
from pydantic import BaseModel, Field


class ExtractedContext(BaseModel):
    """Information extracted directly or inferred from the user's initial marketing query."""
    product_or_service: Optional[str] = Field(
        default=None, 
        description="The product, service, brand, or offering being researched."
    )
    target_audience: Optional[str] = Field(
        default=None, 
        description="Target demographic, B2B/B2C segment, or user personas."
    )
    primary_objective: Optional[str] = Field(
        default=None, 
        description="Core research goal (e.g., market entry, competitor benchmarking, pricing strategy, customer feedback)."
    )
    geographical_scope: Optional[str] = Field(
        default=None, 
        description="Target region, country, city, or global market."
    )
    competitors_mentioned: List[str] = Field(
        default_factory=list, 
        description="Competitors explicitly mentioned or relevant to the domain."
    )
    industry_vertical: Optional[str] = Field(
        default_factory=list, 
        description="Industry or market category (e.g., SaaS, FinTech, E-commerce, Healthcare)."
    )
    constraints_and_budget: Optional[str] = Field(
        default=None, 
        description="Any timeline, budget, or operational constraints specified by the user."
    )


class GapAnalysisResult(BaseModel):
    """Evaluation of whether the extracted context is sufficient for conducting marketing research."""
    is_sufficient: bool = Field(
        description="True if enough context exists to generate a high-quality research brief; False if gaps remain."
    )
    completeness_score: float = Field(
        description="Confidence/completeness score between 0.0 (empty context) and 1.0 (fully specified context)."
    )
    missing_dimensions: List[str] = Field(
        default_factory=list, 
        description="List of missing context dimensions (e.g., target_audience, geographical_scope, competitors)."
    )
    rationale: str = Field(
        description="Detailed explanation of context evaluation and missing dimensions."
    )


class ClarifyingQuestion(BaseModel):
    """A targeted question generated to resolve context gaps, including selectable options."""
    id: str = Field(description="Unique question identifier, e.g., 'q1', 'q2'")
    dimension: str = Field(description="The context dimension being clarified, e.g., 'target_audience'")
    question: str = Field(description="The clear, user-facing question text.")
    why_needed: str = Field(description="Explanation of how this answer will improve the research brief.")
    options: List[str] = Field(
        default_factory=list,
        description="List of suggested options for the user to select from, along with a custom answer option."
    )


class QAResult(BaseModel):
    """Outcome of the QA step after gathering user responses."""
    questions: List[ClarifyingQuestion] = Field(
        default_factory=list, 
        description="List of clarifying questions presented to the user."
    )
    user_answers: Optional[dict] = Field(
        default=None, 
        description="User's responses mapped by question ID."
    )
    resolved: bool = Field(
        default=False, 
        description="Whether all context gaps have been resolved."
    )


class ConfirmationTopic(BaseModel):
    """A specific topic generated during Confirmation Stage to be reviewed/modified by user."""
    topic_name: str = Field(description="Topic title (e.g. 'Research Objective', 'Hypotheses', 'Key Assumptions', 'Competitor Landscape', 'Sources')")
    generated_content: str = Field(description="The generated brief details for this specific topic.")


class ResearchBrief(BaseModel):
    """Final output of Prompt Journey Agent — a comprehensive research prompt for the Retrieval & Research Deep Agent."""
    project_title: str = Field(
        description="A concise, professional title for the marketing research project."
    )
    research_prompt: str = Field(
        description="THE final detailed research prompt generated after confirmation stages, ready for handoff to the downstream Retrieval & Research Deep Agent."
    )


# --- Loop Engineering Evaluation Schemas ---

class QAEvaluationSignal(BaseModel):
    """Structured loop gatekeeper signal evaluated by qa_specialist."""
    questions_asked_so_far: int = Field(default=0, description="Number of questions asked to the user so far.")
    completeness_score: float = Field(default=0.0, description="Completeness score between 0.0 and 1.0.")
    can_proceed_to_stage_2: bool = Field(default=False, description="True ONLY IF questions_asked_so_far >= 3 AND completeness_score >= 0.90.")
    missing_dimensions: List[str] = Field(default_factory=list, description="Remaining underspecified marketing dimensions.")
    recommended_question: Optional[str] = Field(default=None, description="The highest-priority clarifying question to ask next.")
    recommended_options: List[str] = Field(default_factory=list, description="Suggested options ending with Custom answer.")


class BriefEvaluationResult(BaseModel):
    """Self-reflection & evaluator-critic score for the final ResearchBrief."""
    passes_rubric: bool = Field(description="True if score >= 85 and has no prohibited meta-prompt instructions.")
    quality_score: int = Field(description="Quality score from 0 to 100 based on coverage, specificity, and tone.")
    has_prohibited_phrases: bool = Field(default=False, description="True if text contains 'You are a deep agent', 'Act like...', etc.")
    covered_topics: List[str] = Field(default_factory=list, description="List of confirmed topics integrated into the brief.")
    critique_feedback: Optional[str] = Field(default=None, description="Constructive instructions for revising the brief if failed.")


# --- API Request/Response Schemas ---

class StartSessionRequest(BaseModel):
    """Schema for session start parameters (for documentation/typing)."""
    user_query: Optional[str] = Field(default=None, description="The user's initial marketing research query.")
    source_filename: Optional[str] = Field(default=None, description="Original filename of attached document.")
    source_url: Optional[str] = Field(default=None, description="Scraped reference URL.")


class MessageRequest(BaseModel):
    """Request body for POST /api/session/{session_id}/message"""
    user_answer: str = Field(description="The user's answer to the current question or confirmation.")


class InterruptPayload(BaseModel):
    """Structured interrupt data returned when agent needs user input."""
    type: str = Field(description="Tool name: 'ask_user_question' or 'confirm_topic'")
    question: Optional[str] = Field(default=None, description="Question text (for QA)")
    options: Optional[List[str]] = Field(default=None, description="Answer options (for QA)")
    topic_name: Optional[str] = Field(default=None, description="Topic name (for confirmation)")
    generated_content: Optional[str] = Field(default=None, description="Topic content (for confirmation)")


class SessionResponse(BaseModel):
    """Unified API response for all session interaction endpoints."""
    session_id: str
    status: str = Field(description="'interrupted' | 'completed' | 'error'")
    stage: str = Field(description="'QA' | 'CONFIRMATION' | 'COMPLETED'")
    interrupt: Optional[InterruptPayload] = None
    research_brief: Optional[ResearchBrief] = None
    rag_active: Optional[bool] = Field(default=None, description="Whether RAG indexing is active for this session's attachments.")
    error: Optional[str] = None


class ChatMessageOut(BaseModel):
    """A single chat message in history."""
    id: int
    session_id: str
    role: str
    message_type: str
    content: str
    timestamp: str


class ChatHistoryResponse(BaseModel):
    """Response for GET /api/session/{session_id}/history"""
    session_id: str
    status: str
    messages: List[ChatMessageOut]


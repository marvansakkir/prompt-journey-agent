"""
User Simulation Harness.
Simulates human interactive inputs for Stage 1 QA and Stage 2 Confirmation interrupts,
recording execution trajectories and metrics.
"""

import time
import uuid
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from agent import create_prompt_journey_agent
from models import ResearchBrief


class SessionExecutionLog(BaseModel):
    benchmark_id: str
    user_query: str
    questions_asked: List[Dict[str, Any]] = Field(default_factory=list)
    topics_presented: List[Dict[str, Any]] = Field(default_factory=list)
    revisions_presented: List[Dict[str, Any]] = Field(default_factory=list)
    modifications_requested: List[Dict[str, Any]] = Field(default_factory=list)
    latency_seconds: float = 0.0
    turns_count: int = 0
    structured_brief: Optional[ResearchBrief] = None
    success: bool = True
    error: Optional[str] = None


def extract_interrupt_details(interrupt_val: Any) -> Dict[str, Any]:
    """Helper to parse raw LangGraph interrupt payload into structured data."""
    if isinstance(interrupt_val, dict) and "action_requests" in interrupt_val:
        reqs = interrupt_val.get("action_requests", [])
        if reqs:
            req = reqs[0]
            name = req.get("name")
            args = req.get("args", {})
            return {"name": name, "args": args}
    
    # Fallback string parsing
    s_val = str(interrupt_val).lower()
    if "clarifying question" in s_val or "ask_user_question" in s_val:
        return {"name": "ask_user_question", "args": {"question": str(interrupt_val), "options": []}}
    elif "confirmation request" in s_val or "confirm_topic" in s_val:
        return {"name": "confirm_topic", "args": {"topic_name": "Topic", "generated_content": str(interrupt_val)}}
    
    return {"name": "unknown", "args": {}}


def run_simulated_session(
    benchmark_case: Dict[str, Any],
    max_turns: int = 25,
) -> SessionExecutionLog:
    """Executes a full interactive benchmark session with scripted user answers."""
    benchmark_id = benchmark_case.get("id", "benchmark_custom")
    user_query = benchmark_case["user_query"]
    scripted_qa = list(benchmark_case.get("scripted_qa_answers", []))
    confirmation_actions = benchmark_case.get("topic_confirmation_actions", {})

    session_log = SessionExecutionLog(
        benchmark_id=benchmark_id,
        user_query=user_query,
    )

    thread_id = f"eval_{benchmark_id}_{uuid.uuid4().hex[:6]}"
    from rag_engine import set_current_session_id
    from circuit_breaker import CircuitBreakerConfig
    set_current_session_id(thread_id)
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": CircuitBreakerConfig.DEFAULT_RECURSION_LIMIT,
    }
    agent = create_prompt_journey_agent()

    start_time = time.time()
    turns = 0
    qa_index = 0

    try:
        # Initial invocation
        result = agent.invoke({"messages": [{"role": "user", "content": user_query}]}, config=config)
        state = agent.get_state(config)

        while state.next and turns < max_turns:
            turns += 1
            tasks = state.tasks
            interrupt_val = None
            for t in tasks:
                if hasattr(t, "interrupts") and t.interrupts:
                    interrupt_val = t.interrupts[0].value
                    break

            if interrupt_val is None:
                # No interrupt found but state.next is set
                break

            details = extract_interrupt_details(interrupt_val)
            tool_name = details.get("name")
            args = details.get("args", {})

            if tool_name in ["ask_user_question", "ask_user_questions"]:
                q_text = args.get("question", "Clarifying question")
                opts = args.get("options", [])
                
                # Pick scripted answer
                if qa_index < len(scripted_qa):
                    simulated_answer = scripted_qa[qa_index]
                    qa_index += 1
                else:
                    simulated_answer = "Proceed with recommended industry standard for this dimension."

                session_log.questions_asked.append({
                    "turn": turns,
                    "question": q_text,
                    "options": opts,
                    "user_answer": simulated_answer,
                })
                resume_msg = f"User clarifying answer: {simulated_answer}"

            elif tool_name == "confirm_topic":
                topic_name = args.get("topic_name", "Topic")
                content = args.get("generated_content", "")
                is_revision = "[revision]" in topic_name.lower() or "[revision]" in content.lower()

                action = confirmation_actions.get(topic_name, "confirm")
                # If it's a revision, we confirm after receiving the update
                if is_revision:
                    session_log.revisions_presented.append({
                        "turn": turns,
                        "topic_name": topic_name,
                        "content": content,
                    })
                    action = "confirm"

                if str(action).lower().startswith("modify"):
                    mod_details = action.split(":", 1)[1].strip() if ":" in action else "Please refine with more specific competitors and pricing metrics."
                    session_log.modifications_requested.append({
                        "turn": turns,
                        "topic_name": topic_name,
                        "modifications": mod_details,
                    })
                    resume_msg = f"User selected option b (Modify). Custom modifications: {mod_details}"
                    user_action_label = f"Modify: {mod_details}"
                else:
                    resume_msg = "Topic confirmed as written. Proceed to next topic."
                    user_action_label = "Confirmed as written"

                session_log.topics_presented.append({
                    "turn": turns,
                    "topic_name": topic_name,
                    "content": content,
                    "user_action": user_action_label,
                    "is_revision": is_revision,
                })

            else:
                # Unknown interrupt fallback
                resume_msg = "Proceed."

            # Resume agent
            result = agent.invoke({"messages": [{"role": "user", "content": resume_msg}]}, config=config)
            state = agent.get_state(config)

        session_log.latency_seconds = round(time.time() - start_time, 2)
        session_log.turns_count = turns

        # Extract structured brief
        structured_resp = result.get("structured_response") if isinstance(result, dict) else getattr(result, "structured_response", None)
        if structured_resp and isinstance(structured_resp, ResearchBrief):
            session_log.structured_brief = structured_resp
        elif isinstance(structured_resp, dict):
            session_log.structured_brief = ResearchBrief(**structured_resp)

    except Exception as e:
        session_log.success = False
        session_log.error = str(e)
        session_log.latency_seconds = round(time.time() - start_time, 2)

    return session_log

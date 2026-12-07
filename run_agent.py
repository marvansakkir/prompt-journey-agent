import sys
import json
import time
import argparse
from typing import Dict, Any
from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from agent import create_prompt_journey_agent, ask_user_question, confirm_topic
from rag_engine import set_current_session_id
from circuit_breaker import CircuitBreakerConfig
from models import ResearchBrief

load_dotenv()


def format_research_brief(brief: ResearchBrief) -> str:
    """Pretty prints the final ResearchBrief prompt object for downstream handoff."""
    output = []
    output.append("=" * 80)
    output.append(f"          FINAL RESEARCH BRIEF (PROMPT FOR RETRIEVAL & RESEARCH AGENT)")
    output.append(f"          PROJECT: {brief.project_title.upper()}")
    output.append("=" * 80)
    output.append(f"\n{brief.research_prompt}\n")
    output.append("=" * 80)
    return "\n".join(output)


def format_interrupt_payload(interrupt_val: Any) -> str:
    """Formats raw LangGraph interrupt payload dictionary into clean human-readable text."""
    if isinstance(interrupt_val, str):
        return interrupt_val
    if isinstance(interrupt_val, dict) and "action_requests" in interrupt_val:
        action_reqs = interrupt_val.get("action_requests", [])
        if action_reqs:
            req = action_reqs[0]
            name = req.get("name")
            args = req.get("args", {})
            if name in ["ask_user_question", "ask_user_questions"]:
                q_text = args.get("question", "")
                opts = args.get("options", [])
                return ask_user_question(q_text, opts)
            elif name == "confirm_topic":
                topic_name = args.get("topic_name", "Topic")
                content = args.get("generated_content", "")
                return confirm_topic(topic_name, content)
    return str(interrupt_val)


def invoke_agent_with_retry(agent, payload: dict, config: dict, max_retries: int = 5) -> Any:
    """Invokes agent graph with automatic retry & backoff if Google Gemini API 429 Rate Limit occurs."""
    for attempt in range(1, max_retries + 1):
        try:
            return agent.invoke(payload, config=config)
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "RateLimit" in err_msg:
                backoff_secs = 20 * attempt
                print(f"\n[RATE LIMIT HIT] Google Gemini API free-tier limit reached (429). Waiting {backoff_secs}s before retrying (attempt {attempt}/{max_retries})...")
                time.sleep(backoff_secs)
            else:
                raise e
    # Final attempt
    return agent.invoke(payload, config=config)


def run_prompt_journey(user_query: str, thread_id: str = "session_001") -> Any:
    """Runs the Context Collection and Confirmation stages of the Prompt Journey Agent."""
    print(f"\n[INIT] Initializing Prompt Journey Agent...")
    print(f"[INPUT] Received User Marketing Query: \"{user_query}\"\n")
    
    agent = create_prompt_journey_agent()
    set_current_session_id(thread_id)
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": CircuitBreakerConfig.DEFAULT_RECURSION_LIMIT,
    }
    
    # Step 1: Initial invocation
    input_message = {"messages": [{"role": "user", "content": user_query}]}
    result = invoke_agent_with_retry(agent, input_message, config=config)
    
    # Check if agent interrupted for human feedback (QA or Confirmation Stage)
    state = agent.get_state(config)
    
    while state.next:
        print("\n" + "-" * 70)
        
        # Identify which tool interrupted
        interrupted_tool = None
        interrupt_value = None
        tasks = state.tasks
        for task in tasks:
            if hasattr(task, 'interrupts') and task.interrupts:
                for inter in task.interrupts:
                    interrupt_value = inter.value
                    if "clarifying question" in str(inter.value).lower() or "ask_user_question" in str(inter.value).lower():
                        interrupted_tool = "ask_user_question"
                    elif "confirmation request" in str(inter.value).lower() or "confirm_topic" in str(inter.value).lower():
                        interrupted_tool = "confirm_topic"
                    else:
                        interrupted_tool = "ask_user_question" if "question" in str(inter.value).lower() else "confirm_topic"
        
        formatted_display = format_interrupt_payload(interrupt_value)
        
        if interrupted_tool == "ask_user_question":
            print("[INTERRUPT] STAGE 1 (QA STEP): Clarifying Context Required")
            if formatted_display:
                print(f"\n{formatted_display}")
            
            # Extract options list from interrupt payload for custom answer detection
            options_list = []
            if isinstance(interrupt_value, dict) and "action_requests" in interrupt_value:
                action_reqs = interrupt_value.get("action_requests", [])
                if action_reqs:
                    options_list = action_reqs[0].get("args", {}).get("options", [])
            elif isinstance(interrupt_value, str):
                # Try to parse options from the formatted string
                pass
            
            print("\nPlease select an option letter (a, b, c...) or enter a custom answer.")
            user_answer = input(">> Your answer: ")
            if not user_answer.strip():
                user_answer = "Proceed with standard industry defaults for this dimension."
            else:
                # Check if user selected the 'Custom answer' option by letter
                selected_letter = user_answer.strip().lower()
                if len(selected_letter) == 1 and selected_letter.isalpha() and options_list:
                    option_index = ord(selected_letter) - ord('a')
                    if 0 <= option_index < len(options_list):
                        selected_option = options_list[option_index]
                        if selected_option.strip().lower() == "custom answer":
                            print("\nYou selected 'Custom answer'. Please type your custom response below:")
                            custom_input = input(">> Your custom answer: ")
                            if custom_input.strip():
                                user_answer = custom_input.strip()
                            else:
                                user_answer = "Proceed with standard industry defaults for this dimension."
            
            feedback_message = f"User clarifying answer: {user_answer}"
        else:
            print("[INTERRUPT] STAGE 2 (CONFIRMATION STAGE): Topic Confirmation")
            if formatted_display:
                print(f"\n{formatted_display}")
            user_answer = input("\n>> Choose option [a = Confirm as written / b = Modify]: ")
            if not user_answer.strip() or user_answer.strip().lower() in ['a', 'y', 'yes', 'confirm']:
                feedback_message = "Topic confirmed as written. Proceed to next topic."
            else:
                feedback_message = f"User selected option b (Modify). Custom modifications: {user_answer}"
            
        print("\n[RESUME] Resuming Agent execution...")
        result = invoke_agent_with_retry(
            agent,
            {"messages": [{"role": "user", "content": feedback_message}]},
            config=config
        )
        state = agent.get_state(config)
        
    print("\n[SUCCESS] PROMPT JOURNEY COMPLETED SUCCESSFULLY!")
    
    # Parse structured output if available
    structured_response = result.get("structured_response") if isinstance(result, dict) else getattr(result, "structured_response", None)
    
    if structured_response and isinstance(structured_response, ResearchBrief):
        print("\n" + format_research_brief(structured_response))
        return structured_response
    else:
        print("\nAgent raw response:")
        print(result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prompt Journey Agent Runner")
    parser.add_argument("--query", type=str, help="Initial marketing research query")
    parser.add_argument("--thread", type=str, default="session_demo", help="Session thread ID")
    
    args = parser.parse_args()
    
    query = args.query
    if not query:
        print("=== PROMPT JOURNEY DEEP AGENT: CONTEXT COLLECTION & CONFIRMATION ===")
        query = input("Enter your marketing research query (e.g. 'We want to launch an AI workflow tool for remote engineering teams in the US'): ")
        if not query.strip():
            query = "We are planning to launch a B2B SaaS project management tool targeting remote mid-market software teams in North America."
            
    run_prompt_journey(user_query=query, thread_id=args.thread)

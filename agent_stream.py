"""
Streaming agent execution module for Gradio Chatbot with ChatMessage metadata.
Based on the Gradio guide: https://gradio.app/guides/agents-and-tool-usage

Runs agent.stream() in a dedicated worker thread with thread-safe queue streaming,
avoiding the 'SqliteSaver does not support async methods' error and rendering
live thought accordions and subagent execution in real-time.
"""

import os
import time
import json
import queue
import threading
import asyncio
from typing import AsyncGenerator, Dict, Any, Optional, List, Tuple
import gradio as gr

from models import InterruptPayload, ResearchBrief
from rag_engine import set_current_session_id
from circuit_breaker import CircuitBreakerConfig
import database


SUBAGENT_ICONS = {
    "document_analyst": "📄 Document Analyst",
    "web_researcher": "🌐 Web Researcher",
    "qa_specialist": "🎯 QA Specialist",
    "search_uploaded_document": "🔍 Document Search",
    "internet_search": "🌐 Web Search",
    "ask_user_question": "❓ Clarifying Question",
    "confirm_topic": "📋 Confirmation Topic",
    "task": "🤖 Specialist Subagent Delegation",
}


def _get_tool_friendly_name(name: str) -> str:
    """Returns formatted display title for a tool or sub-agent."""
    return SUBAGENT_ICONS.get(name, f"🔧 {name}")


async def stream_agent_execution(
    agent_instance,
    input_msg: Optional[Dict[str, Any]],
    config: Dict[str, Any],
    session_id: str,
    resume_command: Optional[Any] = None,
) -> AsyncGenerator[Tuple[gr.ChatMessage, Optional[InterruptPayload], Optional[ResearchBrief]], None]:
    """
    Streams agent execution events in real-time using worker thread and queue.
    Yields (ChatMessage, current_interrupt_payload_if_any, current_brief_if_any).
    """
    set_current_session_id(session_id)
    config.setdefault("recursion_limit", CircuitBreakerConfig.DEFAULT_RECURSION_LIMIT)
    start_time = time.time()

    # Initial thinking accordion
    init_msg = gr.ChatMessage(
        role="assistant",
        content="Analyzing marketing context and determining research strategy...",
        metadata={
            "title": "🧠 Orchestrator Planning",
            "status": "pending",
            "id": f"thought_{session_id}_{int(start_time)}",
        }
    )
    yield (init_msg, None, None)

    q = queue.Queue()
    worker_error = []

    def run_worker():
        try:
            set_current_session_id(session_id)
            invoke_target = resume_command if resume_command is not None else input_msg
            for mode, data in agent_instance.stream(
                invoke_target,
                config=config,
                stream_mode=["updates", "messages"],
            ):
                q.put((mode, data))
        except Exception as e:
            worker_error.append(e)
        finally:
            q.put(None)

    worker_thread = threading.Thread(target=run_worker, daemon=True)
    worker_thread.start()

    loop = asyncio.get_running_loop()
    tool_counter = 0

    while True:
        # Check queue without blocking asyncio event loop
        try:
            item = await loop.run_in_executor(None, lambda: q.get(timeout=0.15))
        except queue.Empty:
            if not worker_thread.is_alive() and q.empty():
                break
            await asyncio.sleep(0.05)
            continue

        if item is None:
            break

        mode, data = item

        if mode == "updates" and isinstance(data, dict):
            # Check for tool execution updates
            for node_name, node_update in data.items():
                if node_name == "tools" and isinstance(node_update, dict):
                    # Tool executed
                    tool_counter += 1
                    preview = ""
                    if "messages" in node_update:
                        for m in node_update["messages"]:
                            preview += str(getattr(m, "content", ""))[:300] + "\n"
                    elif "files" in node_update:
                        preview = f"Updated context state files: {list(node_update['files'].keys())}"
                    
                    tool_msg = gr.ChatMessage(
                        role="assistant",
                        content=preview or "Subagent completed research analysis step.",
                        metadata={
                            "title": "🎯 Specialist Subagent Result",
                            "status": "done",
                            "id": f"step_{tool_counter}",
                        }
                    )
                    yield (tool_msg, None, None)

                elif node_name == "model" and isinstance(node_update, dict):
                    # Model made a tool call or output
                    msgs = node_update.get("messages", [])
                    for m in msgs:
                        tool_calls = getattr(m, "tool_calls", [])
                        for tc in tool_calls:
                            tc_name = tc.get("name", "")
                            tc_args = tc.get("args", {})
                            if tc_name == "task":
                                subagent = tc_args.get("subagent_type", "specialist")
                                desc = tc_args.get("description", "")
                                task_msg = gr.ChatMessage(
                                    role="assistant",
                                    content=f"**Delegating to `{subagent}`:**\n{desc}",
                                    metadata={
                                        "title": f"🤖 Delegating to {subagent}",
                                        "status": "pending",
                                    }
                                )
                                yield (task_msg, None, None)
                            elif tc_name in ["internet_search", "search_uploaded_document"]:
                                q_text = tc_args.get("query", "")
                                s_msg = gr.ChatMessage(
                                    role="assistant",
                                    content=f"Query: *{q_text}*",
                                    metadata={
                                        "title": _get_tool_friendly_name(tc_name),
                                        "status": "pending",
                                    }
                                )
                                yield (s_msg, None, None)

        elif mode == "messages":
            # Message chunk (data is tuple of (chunk, metadata))
            pass

    worker_thread.join(timeout=1.0)

    if worker_error:
        err = worker_error[0]
        err_msg = str(err)
        yield (
            gr.ChatMessage(
                role="assistant",
                content=f"An error occurred during agent execution: {err_msg}",
                metadata={"title": "❌ Execution Error", "status": "done"}
            ),
            None,
            None,
        )

    # Inspect state for human-in-the-loop interrupts or final ResearchBrief
    import api
    state = agent_instance.get_state(config)
    interrupt_payload = None
    brief_obj = None

    if state.next:
        interrupt_payload = api._extract_interrupt_payload(state)
        if interrupt_payload:
            stage_name = "QA" if interrupt_payload.type == "ask_user_question" else "CONFIRMATION"
            await database.update_session(session_id, status="interrupted", current_stage=stage_name)

            if interrupt_payload.type == "ask_user_question":
                opts_md = "\n".join([f"- **{chr(97 + i)})** {opt}" for i, opt in enumerate(interrupt_payload.options)])
                content_text = f"### ❓ Clarifying Question\n\n**{interrupt_payload.question}**\n\n{opts_md}"
                qa_msg = gr.ChatMessage(
                    role="assistant",
                    content=content_text,
                    metadata={"title": "🎯 QA Specialist Question", "status": "done"}
                )
                await database.add_chat_message(
                    session_id=session_id,
                    role="agent",
                    message_type="question",
                    content=interrupt_payload.model_dump_json(),
                    metadata=qa_msg.metadata,
                )
                yield (qa_msg, interrupt_payload, None)

            elif interrupt_payload.type == "confirm_topic":
                content_text = (
                    f"### 📋 Stage 2: Topic Confirmation — **{interrupt_payload.topic_name}**\n\n"
                    f"```markdown\n{interrupt_payload.generated_content}\n```\n\n"
                    f"*Please confirm as written or provide your modifications below.*"
                )
                confirm_msg = gr.ChatMessage(
                    role="assistant",
                    content=content_text,
                    metadata={"title": f"📋 Confirmation: {interrupt_payload.topic_name}", "status": "done"}
                )
                await database.add_chat_message(
                    session_id=session_id,
                    role="agent",
                    message_type="confirmation",
                    content=interrupt_payload.model_dump_json(),
                    metadata=confirm_msg.metadata,
                )
                yield (confirm_msg, interrupt_payload, None)
    else:
        # Agent completed execution!
        await database.update_session(session_id, status="completed", current_stage="COMPLETED")
        brief_obj = api._extract_research_brief({}, state)
        if brief_obj:
            brief_content = (
                f"# 🎯 Final Research Brief\n\n"
                f"### **Project Title**: {brief_obj.project_title}\n\n"
                f"---\n\n"
                f"### **Synthesized Research Prompt**:\n\n"
                f"```markdown\n{brief_obj.research_prompt}\n```"
            )
            brief_msg = gr.ChatMessage(
                role="assistant",
                content=brief_content,
                metadata={"title": "🎯 Final Research Brief", "status": "done"}
            )
            await database.add_chat_message(
                session_id=session_id,
                role="agent",
                message_type="brief",
                content=brief_obj.model_dump_json(),
                metadata=brief_msg.metadata,
            )
            yield (brief_msg, None, brief_obj)
        else:
            done_msg = gr.ChatMessage(
                role="assistant",
                content="Research journey step completed successfully.",
                metadata={"title": "✅ Completed", "status": "done"}
            )
            yield (done_msg, None, None)

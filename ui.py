import os
import re
import uuid
import json
import sqlite3
import asyncio
from typing import Optional, Tuple, List, Dict, Any, AsyncGenerator

import gradio as gr
from langgraph.checkpoint.sqlite import SqliteSaver

import database
from agent import create_prompt_journey_agent
from agent_stream import stream_agent_execution
from content_extractor import (
    extract_file_content,
    extract_url_content,
    build_enriched_query,
)
from rag_engine import (
    RAG_THRESHOLD,
    chunk_text,
    create_rag_collection,
    set_current_session_id,
)
from models import (
    InterruptPayload,
    ResearchBrief,
)

CHECKPOINT_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "prompt_journey_checkpoints.db"
)

# Global agent & checkpointer handles for standalone UI execution
ui_checkpointer_conn = None
ui_checkpointer = None
ui_agent = None


async def ensure_backend_initialized():
    """Ensures database and checkpointer agent are initialized."""
    global ui_checkpointer_conn, ui_checkpointer, ui_agent
    import api

    if getattr(api, "agent_instance", None) is not None:
        ui_agent = api.agent_instance
        return ui_agent

    if ui_agent is None:
        await database.init_db()
        ui_checkpointer_conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)
        ui_checkpointer = SqliteSaver(ui_checkpointer_conn)
        ui_agent = create_prompt_journey_agent(checkpointer=ui_checkpointer)
        api.agent_instance = ui_agent
        api.checkpointer = ui_checkpointer
        api.checkpointer_conn = ui_checkpointer_conn
    return ui_agent


def format_qa_display(question: str, options: List[str]) -> str:
    """Format QA question and options in markdown."""
    lines = [f"### ❓ Clarifying Question\n\n**{question}**\n\n*Please select an option below or type a custom answer:*"]
    return "\n".join(lines)


def format_confirmation_display(topic_name: str, generated_content: str) -> str:
    """Format Confirmation topic and draft in markdown."""
    return (
        f"### 📋 Stage 2: Topic Confirmation — **{topic_name}**\n\n"
        f"```markdown\n{generated_content}\n```\n\n"
        f"*Choose whether to confirm as written or modify below.*"
    )


def format_brief_display(brief: ResearchBrief) -> str:
    """Format final research brief for presentation."""
    return (
        f"# 🎯 Final Research Brief\n\n"
        f"### **Project Title**: {brief.project_title}\n\n"
        f"---\n\n"
        f"### **Synthesized Research Prompt (for Downstream Research Agent)**:\n\n"
        f"```markdown\n{brief.research_prompt}\n```"
    )


def extract_url_from_text(text: str) -> Tuple[str, Optional[str]]:
    """Extracts first HTTP/HTTPS URL from text if present, returning cleaned text and extracted URL."""
    if not text:
        return "", None
    url_pattern = r'https?://[^\s<>"]+|www\.[^\s<>"]+'
    match = re.search(url_pattern, text)
    if match:
        found_url = match.group(0)
        cleaned_text = text[:match.start()] + text[match.end():]
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
        return cleaned_text, found_url
    return text.strip(), None


async def handle_start_session(
    user_query: Any,
    chat_history: Optional[List[Any]] = None,
):
    """
    Generator streaming start of research journey session from multimodal input.
    Yields 13 UI state components progressively.
    """
    import api
    await ensure_backend_initialized()

    extracted_query = ""
    extracted_file = None

    if isinstance(user_query, dict):
        extracted_query = user_query.get("text", "") or ""
        files_list = user_query.get("files", []) or []
        if files_list:
            extracted_file = files_list[0]
    elif isinstance(user_query, str):
        extracted_query = user_query

    cleaned_query, found_url = extract_url_from_text(extracted_query)
    query_str = cleaned_query or extracted_query.strip()
    url_str = found_url or ""

    file_text = None
    filename = None
    if extracted_file is not None:
        file_path = extracted_file if isinstance(extracted_file, str) else getattr(extracted_file, "name", None)
        if file_path and os.path.exists(file_path):
            filename = os.path.basename(file_path)
            try:
                with open(file_path, "rb") as f:
                    file_bytes = f.read()
                if len(file_bytes) > 0:
                    file_text = extract_file_content(file_bytes, filename)
            except Exception as e:
                gr.Warning(f"Failed to read file '{filename}': {str(e)}")

    url_text = None
    if url_str:
        try:
            url_text = extract_url_content(url_str, max_chars=15000)
        except Exception as e:
            gr.Warning(f"Failed to scrape URL '{url_str}': {str(e)}")

    if not query_str and not file_text and not url_text:
        gr.Warning("Please enter a research prompt, attach a file, or provide a URL.")
        yield (
            chat_history or [],
            "",
            "⚠️ Please provide an initial query or attachment",
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            "",
            gr.update(choices=[], value=None),
            "",
            "",
            "",
            "",
            gr.update(value="Confirm as written"),
        )
        return

    session_id = f"sess_{uuid.uuid4().hex[:12]}"
    rag_collection_id = None
    rag_summary = None

    if file_text and len(file_text) > RAG_THRESHOLD:
        try:
            rag_collection_id = f"rag_{session_id}"
            chunks = chunk_text(file_text)
            create_rag_collection(
                session_id=session_id,
                chunks=chunks,
                source_filename=filename,
            )
            preview_len = min(2000, len(file_text))
            rag_summary = (
                file_text[:preview_len].strip()
                + f"\n\n[... Large document contains {len(file_text):,} total characters split into {len(chunks)} searchable chunks. "
                + "Use the `search_uploaded_document` tool to retrieve specific sections ...]"
            )
        except Exception as e:
            print(f"[RAG Warning]: Failed to build RAG index ({e})")
            rag_collection_id = None

    enriched_query = build_enriched_query(
        user_query=query_str,
        file_text=file_text if not rag_collection_id else None,
        file_name=filename,
        url_text=url_text,
        url=url_str if url_text else None,
        rag_summary=rag_summary,
    )

    await database.create_session(
        session_id=session_id,
        user_query=enriched_query,
        source_filename=filename,
        source_url=url_str if url_str else None,
        rag_collection_id=rag_collection_id,
    )
    user_display = query_str or f"Attached context from {filename or url_str}"
    await database.add_chat_message(
        session_id=session_id,
        role="user",
        message_type="query",
        content=user_display,
    )

    history = list(chat_history or [])
    history.append(gr.ChatMessage(role="user", content=user_display))

    status_text = f"🟢 Session: `{session_id}` | Status: `Running` | Stage: `Context Collection`"
    yield (
        history,
        session_id,
        status_text,
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        "",
        gr.update(choices=[], value=None),
        "",
        "",
        "",
        "",
        gr.update(value="Confirm as written"),
    )

    meta = {
        "session_id": session_id,
        "source_filename": filename,
        "source_url": url_str if url_str else None,
        "is_rag": bool(rag_collection_id),
    }
    langfuse_handler = api._create_langfuse_handler(session_id=session_id, metadata=meta)
    callbacks = [langfuse_handler] if langfuse_handler else []

    config = {
        "configurable": {"thread_id": session_id},
        "callbacks": callbacks,
        "metadata": meta,
    }
    input_msg = {"messages": [{"role": "user", "content": enriched_query}]}

    last_inter: Optional[InterruptPayload] = None
    last_brief: Optional[ResearchBrief] = None

    async for (chat_msg, inter_payload, brief_obj) in stream_agent_execution(
        agent_instance=api.agent_instance,
        input_msg=input_msg,
        config=config,
        session_id=session_id,
    ):
        history.append(chat_msg)
        if inter_payload:
            last_inter = inter_payload
        if brief_obj:
            last_brief = brief_obj

        yield (
            history,
            session_id,
            status_text,
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            "",
            gr.update(choices=[], value=None),
            "",
            "",
            "",
            "",
            gr.update(value="Confirm as written"),
        )

    # Final post-stream state update
    if last_inter:
        stage = "QA" if last_inter.type == "ask_user_question" else "CONFIRMATION"
        status_text = f"🟢 Session: `{session_id}` | Status: `Interrupted` | Stage: `{stage}`"

        if stage == "QA":
            q_text = last_inter.question or "Please answer the clarifying question:"
            opts = last_inter.options or ["Option A", "Option B", "Custom answer"]
            formatted_q = format_qa_display(q_text, opts)
            yield (
                history,
                session_id,
                status_text,
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                "",
                gr.update(choices=opts, value=opts[0] if opts else None),
                "",
                formatted_q,
                "",
                "",
                gr.update(value="Confirm as written"),
            )
        else:
            topic = last_inter.topic_name or "Topic"
            content = last_inter.generated_content or ""
            formatted_c = format_confirmation_display(topic, content)
            yield (
                history,
                session_id,
                status_text,
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                gr.update(choices=[], value=None),
                "",
                "",
                formatted_c,
                "",
                gr.update(value="Confirm as written"),
            )
    elif last_brief:
        brief_md = format_brief_display(last_brief)
        status_text = f"🎉 Session: `{session_id}` | Status: `Completed`"
        yield (
            history,
            session_id,
            status_text,
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            brief_md,
            gr.update(choices=[], value=None),
            "",
            "",
            "",
            "",
            gr.update(value="Confirm as written"),
        )


async def handle_submit_qa(
    session_id: str,
    selected_option: Optional[str],
    custom_answer: str,
    chat_history: List[Any],
):
    """Submits answer to clarifying question and streams agent continuation."""
    import api
    if not session_id:
        gr.Warning("No active session found.")
        yield (
            chat_history,
            "⚠️ No active session",
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            "",
            gr.update(choices=[], value=None),
            "",
            "",
            "",
            "",
            gr.update(value="Confirm as written"),
        )
        return

    if custom_answer and custom_answer.strip():
        answer = custom_answer.strip()
    elif selected_option and selected_option.strip() and selected_option != "Custom answer":
        answer = selected_option.strip()
    elif selected_option == "Custom answer" and custom_answer:
        answer = custom_answer.strip()
    else:
        answer = "Proceed with standard defaults."

    history = list(chat_history or [])
    history.append(gr.ChatMessage(role="user", content=f"Answer: {answer}"))

    await database.add_chat_message(
        session_id=session_id,
        role="user",
        message_type="answer",
        content=answer,
    )

    session = await database.get_session(session_id)
    meta = {
        "session_id": session_id,
        "turn_type": "user_response",
        "stage": session.get("current_stage") if session else "QA",
    }
    langfuse_handler = api._create_langfuse_handler(session_id=session_id, metadata=meta)
    callbacks = [langfuse_handler] if langfuse_handler else []

    config = {
        "configurable": {"thread_id": session_id},
        "callbacks": callbacks,
        "metadata": meta,
    }
    input_msg = {"messages": [{"role": "user", "content": f"User clarifying answer: {answer}"}]}

    status_text = f"🟢 Session: `{session_id}` | Status: `Running` | Stage: `QA In-Progress`"
    yield (
        history,
        status_text,
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        "",
        gr.update(choices=[], value=None),
        "",
        "",
        "",
        "",
        gr.update(value="Confirm as written"),
    )

    last_inter: Optional[InterruptPayload] = None
    last_brief: Optional[ResearchBrief] = None

    async for (chat_msg, inter_payload, brief_obj) in stream_agent_execution(
        agent_instance=api.agent_instance,
        input_msg=input_msg,
        config=config,
        session_id=session_id,
    ):
        history.append(chat_msg)
        if inter_payload:
            last_inter = inter_payload
        if brief_obj:
            last_brief = brief_obj

        yield (
            history,
            status_text,
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            "",
            gr.update(choices=[], value=None),
            "",
            "",
            "",
            "",
            gr.update(value="Confirm as written"),
        )

    if last_inter:
        stage = "QA" if last_inter.type == "ask_user_question" else "CONFIRMATION"
        status_text = f"🟢 Session: `{session_id}` | Status: `Interrupted` | Stage: `{stage}`"

        if stage == "QA":
            q_text = last_inter.question or "Please answer the clarifying question:"
            opts = last_inter.options or ["Option A", "Option B", "Custom answer"]
            formatted_q = format_qa_display(q_text, opts)
            yield (
                history,
                status_text,
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                "",
                gr.update(choices=opts, value=opts[0] if opts else None),
                "",
                formatted_q,
                "",
                "",
                gr.update(value="Confirm as written"),
            )
        else:
            topic = last_inter.topic_name or "Topic"
            content = last_inter.generated_content or ""
            formatted_c = format_confirmation_display(topic, content)
            yield (
                history,
                status_text,
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                gr.update(choices=[], value=None),
                "",
                "",
                formatted_c,
                "",
                gr.update(value="Confirm as written"),
            )
    elif last_brief:
        brief_md = format_brief_display(last_brief)
        status_text = f"🎉 Session: `{session_id}` | Status: `Completed`"
        yield (
            history,
            status_text,
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            brief_md,
            gr.update(choices=[], value=None),
            "",
            "",
            "",
            "",
            gr.update(value="Confirm as written"),
        )


async def handle_submit_confirmation(
    session_id: str,
    choice: str,
    modification_text: str,
    chat_history: List[Any],
):
    """Submits confirmation or modification of a Stage 2 topic and streams agent continuation."""
    import api
    if not session_id:
        gr.Warning("No active session found.")
        yield (
            chat_history,
            "⚠️ No active session",
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            "",
            gr.update(choices=[], value=None),
            "",
            "",
            "",
            "",
            gr.update(value="Confirm as written"),
        )
        return

    if choice == "Confirm as written":
        feedback_message = "Topic confirmed as written. Proceed to next topic."
        user_display = "Confirmed topic as written."
    else:
        mod = modification_text.strip() if modification_text else "Please refine this section."
        feedback_message = f"User selected option b (Modify). Custom modifications: {mod}"
        user_display = f"Modifications: {mod}"

    history = list(chat_history or [])
    history.append(gr.ChatMessage(role="user", content=user_display))

    await database.add_chat_message(
        session_id=session_id,
        role="user",
        message_type="answer",
        content=feedback_message,
    )

    session = await database.get_session(session_id)
    meta = {
        "session_id": session_id,
        "turn_type": "topic_confirmation",
        "stage": "CONFIRMATION",
    }
    langfuse_handler = api._create_langfuse_handler(session_id=session_id, metadata=meta)
    callbacks = [langfuse_handler] if langfuse_handler else []

    config = {
        "configurable": {"thread_id": session_id},
        "callbacks": callbacks,
        "metadata": meta,
    }
    input_msg = {"messages": [{"role": "user", "content": feedback_message}]}

    status_text = f"🟢 Session: `{session_id}` | Status: `Running` | Stage: `Topic Revision`"
    yield (
        history,
        status_text,
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        "",
        gr.update(choices=[], value=None),
        "",
        "",
        "",
        "",
        gr.update(value="Confirm as written"),
    )

    last_inter: Optional[InterruptPayload] = None
    last_brief: Optional[ResearchBrief] = None

    async for (chat_msg, inter_payload, brief_obj) in stream_agent_execution(
        agent_instance=api.agent_instance,
        input_msg=input_msg,
        config=config,
        session_id=session_id,
    ):
        history.append(chat_msg)
        if inter_payload:
            last_inter = inter_payload
        if brief_obj:
            last_brief = brief_obj

        yield (
            history,
            status_text,
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            "",
            gr.update(choices=[], value=None),
            "",
            "",
            "",
            "",
            gr.update(value="Confirm as written"),
        )

    if last_inter:
        stage = "QA" if last_inter.type == "ask_user_question" else "CONFIRMATION"
        status_text = f"🟢 Session: `{session_id}` | Status: `Interrupted` | Stage: `{stage}`"

        if stage == "CONFIRMATION":
            topic = last_inter.topic_name or "Topic"
            content = last_inter.generated_content or ""
            formatted_c = format_confirmation_display(topic, content)
            yield (
                history,
                status_text,
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                gr.update(choices=[], value=None),
                "",
                "",
                formatted_c,
                "",
                gr.update(value="Confirm as written"),
            )
        else:
            q_text = last_inter.question or "Please answer the clarifying question:"
            opts = last_inter.options or ["Option A", "Option B", "Custom answer"]
            formatted_q = format_qa_display(q_text, opts)
            yield (
                history,
                status_text,
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                "",
                gr.update(choices=opts, value=opts[0] if opts else None),
                "",
                formatted_q,
                "",
                "",
                gr.update(value="Confirm as written"),
            )
    elif last_brief:
        brief_md = format_brief_display(last_brief)
        status_text = f"🎉 Session: `{session_id}` | Status: `Completed`"
        yield (
            history,
            status_text,
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=True),
            brief_md,
            gr.update(choices=[], value=None),
            "",
            "",
            "",
            "",
            gr.update(value="Confirm as written"),
        )


async def load_session_history(session_id: str):
    """Loads chat messages and status when a user selects a past session from history."""
    if not session_id:
        return (
            [],
            "",
            "🟢 Ready to start new session",
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            "",
        )

    session = await database.get_session(session_id)
    raw_msgs = await database.get_chat_history(session_id)
    history: List[gr.ChatMessage] = []

    for msg in raw_msgs:
        role = "user" if msg.get("role") == "user" else "assistant"
        msg_type = msg.get("message_type", "")
        content = msg.get("content", "")
        meta = msg.get("metadata")

        if msg_type == "question":
            try:
                data = json.loads(content)
                q_text = data.get("question", content)
                opts = data.get("options", [])
                opts_md = "\n".join([f"- **{chr(97 + i)})** {opt}" for i, opt in enumerate(opts)])
                content_display = f"### ❓ Clarifying Question\n\n**{q_text}**\n\n{opts_md}"
                history.append(gr.ChatMessage(role="assistant", content=content_display, metadata=meta or {"title": "🎯 QA Specialist Question", "status": "done"}))
            except Exception:
                history.append(gr.ChatMessage(role="assistant", content=content, metadata=meta))
        elif msg_type == "confirmation":
            try:
                data = json.loads(content)
                topic = data.get("topic_name", "Topic")
                gen_content = data.get("generated_content", "")
                content_display = f"### 📋 Stage 2: Topic Confirmation — **{topic}**\n\n```markdown\n{gen_content}\n```"
                history.append(gr.ChatMessage(role="assistant", content=content_display, metadata=meta or {"title": f"📋 Confirmation: {topic}", "status": "done"}))
            except Exception:
                history.append(gr.ChatMessage(role="assistant", content=content, metadata=meta))
        elif msg_type == "brief" or msg_type == "research_brief":
            try:
                data = json.loads(content)
                brief = ResearchBrief(**data)
                brief_display = (
                    f"# 🎯 Final Research Brief\n\n"
                    f"### **Project Title**: {brief.project_title}\n\n"
                    f"---\n\n"
                    f"### **Synthesized Research Prompt**:\n\n"
                    f"```markdown\n{brief.research_prompt}\n```"
                )
                history.append(gr.ChatMessage(role="assistant", content=brief_display, metadata=meta or {"title": "🎯 Final Research Brief", "status": "done"}))
            except Exception:
                history.append(gr.ChatMessage(role="assistant", content=content, metadata=meta))
        else:
            history.append(gr.ChatMessage(role=role, content=content, metadata=meta))

    stage = session.get("current_stage", "QA") if session else "QA"
    status_str = session.get("status", "active") if session else "active"
    status_text = f"🟢 Session: `{session_id}` | Status: `{status_str}` | Stage: `{stage}`"

    return (
        history,
        session_id,
        status_text,
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        "",
    )


async def get_history_choices() -> List[Tuple[str, str]]:
    """Fetches past sessions formatted as (label, session_id) choices for history list."""
    try:
        sessions = await database.list_all_sessions(limit=30)
        choices = []
        for s in sessions:
            s_id = s.get("session_id", "")
            q = (s.get("user_query") or "Untitled Session").strip()
            q_preview = (q[:45] + "...") if len(q) > 45 else q
            label = f"💬 {q_preview} ({s.get('status', 'active')})"
            choices.append((label, s_id))
        return choices
    except Exception as e:
        print(f"[History fetch error]: {e}")
        return []


def reset_session():
    """Resets the UI for a fresh session."""
    return (
        {"text": "", "files": []},
        [],
        "",
        "🟢 **Status:** Ready to start new session",
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        "",
        gr.update(choices=[], value=None),
        "",
        "",
        "",
        "",
        gr.update(value="Confirm as written"),
    )


# --- Custom CSS for Modern Gradio Agent Look & Feel ---
CUSTOM_CSS = """
/* ChatGPT & Gradio Agents layout aesthetics */
.gradio-container {
    max-width: 1050px !important;
    margin: 0 auto !important;
    padding-top: 10px !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
}

/* Header bar */
.chatgpt-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 16px;
    border-bottom: 1px solid rgba(128, 128, 128, 0.2);
    margin-bottom: 8px;
    background: transparent;
}

.chatgpt-title {
    text-align: center;
    margin: 0 !important;
}
.chatgpt-title h2 {
    margin: 0 !important;
    font-size: 1.25rem !important;
    font-weight: 600 !important;
}

/* Header icon buttons */
.icon-action-btn {
    min-width: 42px !important;
    max-width: 42px !important;
    height: 42px !important;
    border-radius: 50% !important;
    font-size: 1.15rem !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    cursor: pointer !important;
    border: 1px solid rgba(128, 128, 128, 0.2) !important;
    background: rgba(128, 128, 128, 0.08) !important;
    transition: all 0.2s ease !important;
}
.icon-action-btn:hover {
    background: rgba(128, 128, 128, 0.2) !important;
    transform: scale(1.05);
}

/* Status Pill */
.status-bar-pill {
    text-align: center;
    font-size: 0.85rem;
    color: #6b7280;
    margin-bottom: 6px;
}

/* Chatbot container */
#chatbot-container {
    border-radius: 12px !important;
    border: 1px solid rgba(128, 128, 128, 0.15) !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
}

/* Sticky Unified Input Dock */
.unified-dock-container {
    margin-top: 12px !important;
    position: relative;
    padding: 4px;
}

/* Floating interactive panels */
.floating-stage-panel {
    border-radius: 12px !important;
    border: 1px solid rgba(59, 130, 246, 0.3) !important;
    background: rgba(59, 130, 246, 0.03) !important;
    padding: 16px !important;
    margin-top: 10px !important;
    margin-bottom: 10px !important;
}

/* History sidebar panel */
.history-drawer {
    border-radius: 8px !important;
    padding: 12px !important;
    margin-bottom: 12px !important;
    border: 1px solid rgba(128, 128, 128, 0.25) !important;
    background: rgba(128, 128, 128, 0.04) !important;
}
"""


def create_gradio_app():
    """Builds and returns the modern Gradio Chatbot Agent UI application."""
    with gr.Blocks(title="Marketing Research System") as demo:
        session_id_state = gr.State(value="")

        # Top Header Bar
        with gr.Row(elem_classes=["chatgpt-header"]):
            # Left: History toggle icon
            history_toggle_btn = gr.Button(
                "🕒",
                elem_classes=["icon-action-btn"],
                scale=0,
            )

            # Center: Title
            with gr.Column(scale=8):
                gr.Markdown(
                    "## 📈 Marketing Research System — Prompt Journey",
                    elem_classes=["chatgpt-title"],
                )

            # Right: Plus icon for New Session
            new_session_btn = gr.Button(
                "➕",
                elem_classes=["icon-action-btn"],
                scale=0,
            )

        # Status Bar: subtle inline pill
        status_display = gr.Markdown(
            "🟢 **Ready to start new session**",
            elem_classes=["status-bar-pill"],
        )

        # 1. Main Unified Input Box
        with gr.Row(elem_classes=["unified-dock-container"]):
            multimodal_input = gr.MultimodalTextbox(
                placeholder="Ask a marketing research query, paste reference URLs, or attach files...",
                file_types=[".pdf", ".docx", ".txt", ".md"],
                show_label=False,
                scale=10,
                interactive=True,
                file_count="single",
            )

        # 2. Clarifying Question & Confirmation Panels
        with gr.Group(visible=False, elem_classes=["floating-stage-panel"]) as qa_group:
            qa_markdown = gr.Markdown("")
            qa_radio = gr.Radio(
                label="Select Suggested Answer",
                choices=[],
                interactive=True,
            )
            qa_custom_input = gr.Textbox(
                label="Or enter custom answer / details",
                placeholder="Type your custom response here...",
                lines=2,
            )
            submit_qa_btn = gr.Button("📤 Submit Clarifying Answer", variant="primary")

        with gr.Group(visible=False, elem_classes=["floating-stage-panel"]) as confirm_group:
            confirm_markdown = gr.Markdown("")
            confirm_radio = gr.Radio(
                label="Action",
                choices=["Confirm as written", "Modify"],
                value="Confirm as written",
                interactive=True,
            )
            confirm_custom_input = gr.Textbox(
                label="Custom Modifications (if modifying)",
                placeholder="Provide your specific feedback or adjustments...",
                lines=3,
                visible=False,
            )
            submit_confirm_btn = gr.Button("✅ Submit Confirmation", variant="primary")

        with gr.Group(visible=False, elem_classes=["floating-stage-panel"]) as brief_group:
            brief_markdown = gr.Markdown("")

        # 3. History Drawer
        with gr.Column(visible=False, elem_classes=["history-drawer"]) as history_panel:
            with gr.Row():
                gr.Markdown("### 📜 Interactive Journey Log & Session History")
                close_history_btn = gr.Button("✕ Close", size="sm", scale=0)

            refresh_history_btn = gr.Button("🔄 Refresh History List", size="sm")
            history_selector = gr.Radio(
                label="Select a previous session to inspect:",
                choices=[],
                interactive=True,
            )

        # Interactive conversation & agent thoughts/tools chatbot
        chatbot = gr.Chatbot(
            label="Agent Thought & Tool Execution Stream",
            elem_id="chatbot-container",
            height=540,
            show_label=True,
        )

        # --- Event Wiring ---

        def on_confirm_radio_change(val):
            return gr.update(visible=(val == "Modify"))

        confirm_radio.change(
            fn=on_confirm_radio_change,
            inputs=[confirm_radio],
            outputs=[confirm_custom_input],
        )

        async def on_toggle_history(current_visible):
            new_vis = not current_visible
            choices = await get_history_choices() if new_vis else []
            return gr.update(visible=new_vis), gr.update(choices=choices, value=None)

        history_panel_visible = gr.State(value=False)

        history_toggle_btn.click(
            fn=on_toggle_history,
            inputs=[history_panel_visible],
            outputs=[history_panel, history_selector],
        ).then(
            fn=lambda v: not v,
            inputs=[history_panel_visible],
            outputs=[history_panel_visible],
        )

        close_history_btn.click(
            fn=lambda: (gr.update(visible=False), False),
            inputs=[],
            outputs=[history_panel, history_panel_visible],
        )

        refresh_history_btn.click(
            fn=get_history_choices,
            inputs=[],
            outputs=[history_selector],
        )

        history_selector.change(
            fn=load_session_history,
            inputs=[history_selector],
            outputs=[
                chatbot,
                session_id_state,
                status_display,
                qa_group,
                confirm_group,
                brief_group,
                brief_markdown,
            ],
        )

        # Start session on Multimodal input submit
        multimodal_input.submit(
            fn=handle_start_session,
            inputs=[multimodal_input, chatbot],
            outputs=[
                chatbot,
                session_id_state,
                status_display,
                qa_group,
                confirm_group,
                brief_group,
                brief_markdown,
                qa_radio,
                qa_custom_input,
                qa_markdown,
                confirm_markdown,
                confirm_custom_input,
                confirm_radio,
            ],
        ).then(
            fn=lambda: {"text": "", "files": []},
            inputs=[],
            outputs=[multimodal_input],
        )

        # QA submit click
        submit_qa_btn.click(
            fn=handle_submit_qa,
            inputs=[session_id_state, qa_radio, qa_custom_input, chatbot],
            outputs=[
                chatbot,
                status_display,
                qa_group,
                confirm_group,
                brief_group,
                brief_markdown,
                qa_radio,
                qa_custom_input,
                qa_markdown,
                confirm_markdown,
                confirm_custom_input,
                confirm_radio,
            ],
        )

        # Confirmation submit click
        submit_confirm_btn.click(
            fn=handle_submit_confirmation,
            inputs=[session_id_state, confirm_radio, confirm_custom_input, chatbot],
            outputs=[
                chatbot,
                status_display,
                qa_group,
                confirm_group,
                brief_group,
                brief_markdown,
                qa_radio,
                qa_custom_input,
                qa_markdown,
                confirm_markdown,
                confirm_custom_input,
                confirm_radio,
            ],
        )

        # New Session (+) button click
        new_session_btn.click(
            fn=reset_session,
            inputs=[],
            outputs=[
                multimodal_input,
                chatbot,
                session_id_state,
                status_display,
                qa_group,
                confirm_group,
                brief_group,
                brief_markdown,
                qa_radio,
                qa_custom_input,
                qa_markdown,
                confirm_markdown,
                confirm_custom_input,
                confirm_radio,
            ],
        )

    return demo


if __name__ == "__main__":
    app_demo = create_gradio_app()
    app_demo.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=gr.themes.Soft(), css=CUSTOM_CSS)

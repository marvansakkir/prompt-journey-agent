import os
import uuid
import json
import sqlite3
import asyncio
import time
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, status, Form, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError

import database
from agent import create_prompt_journey_agent
from circuit_breaker import CircuitBreakerConfig, get_session_loop_guard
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
    rag_collection_exists,
)
from models import (
    StartSessionRequest,
    MessageRequest,
    InterruptPayload,
    SessionResponse,
    ChatHistoryResponse,
    ChatMessageOut,
    ResearchBrief,
)

# SQLite Checkpointer Database Path
CHECKPOINT_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "prompt_journey_checkpoints.db"
)

# Global instances initialized on app startup
checkpointer_conn = None
checkpointer = None
agent_instance = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan handler to initialize database tables and checkpointer on startup."""
    global checkpointer_conn, checkpointer, agent_instance

    # Initialize custom SQLite database tables (sessions and chat_messages)
    await database.init_db()

    # Initialize LangGraph SQLite checkpointer
    checkpointer_conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(checkpointer_conn)

    # Build Prompt Journey Agent instance with persistent SQLite checkpointer
    agent_instance = create_prompt_journey_agent(checkpointer=checkpointer)

    yield

    # Clean up checkpointer connection on shutdown
    if checkpointer_conn:
        checkpointer_conn.close()


app = FastAPI(
    title="Prompt Journey Deep Agent API",
    description="HTTP API for Stage 1 (Context Collection) & Stage 2 (Confirmation) of Marketing Research System",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _create_langfuse_handler(session_id: str, metadata: Optional[Dict[str, Any]] = None):
    """Create a Langfuse callback handler for tracing a session.
    Returns None if Langfuse credentials are not configured or on import failure."""
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not public_key or not secret_key:
        return None

    try:
        from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
        return LangfuseCallbackHandler(public_key=public_key)
    except Exception as e:
        print(f"[Langfuse] Warning: Could not initialize CallbackHandler: {e}")
        return None


def _invoke_worker(input_msg: dict, config: dict) -> Any:
    """Helper executed in worker thread to propagate session context and invoke agent."""
    thread_id = config.get("configurable", {}).get("thread_id")
    if thread_id:
        set_current_session_id(thread_id)
    return agent_instance.invoke(input_msg, config=config)


def _invoke_agent_sync(input_msg: dict, config: dict, max_retries: int = 5) -> Any:
    """Synchronously invokes agent with retry for 429 rate limits."""
    for attempt in range(1, max_retries + 1):
        try:
            return _invoke_worker(input_msg, config)
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "RateLimit" in err_str:
                backoff = 15 * attempt
                time.sleep(backoff)
            else:
                raise e
    return _invoke_worker(input_msg, config)


async def _invoke_agent_async(input_msg: dict, config: dict, max_retries: int = 5) -> Any:
    """Asynchronously invokes agent in an executor thread with retry for 429 rate limits."""
    loop = asyncio.get_running_loop()
    for attempt in range(1, max_retries + 1):
        try:
            return await loop.run_in_executor(
                None, _invoke_worker, input_msg, config
            )
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "RateLimit" in err_str:
                backoff = 15 * attempt
                await asyncio.sleep(backoff)
            else:
                raise e
    return await loop.run_in_executor(None, _invoke_worker, input_msg, config)


def _extract_interrupt_payload(state) -> Optional[InterruptPayload]:
    """Parses LangGraph state interrupt objects and extracts question/options or confirmation payload."""
    if not state.next:
        return None

    tasks = getattr(state, "tasks", [])
    for task in tasks:
        interrupts = getattr(task, "interrupts", [])
        for inter in interrupts:
            val = getattr(inter, "value", None)
            if not val:
                continue

            # Case A: Dictionary payload with action_requests
            if isinstance(val, dict) and "action_requests" in val:
                reqs = val.get("action_requests", [])
                if reqs:
                    req = reqs[0]
                    name = req.get("name")
                    args = req.get("args", {})
                    if name in ["ask_user_question", "ask_user_questions"]:
                        return InterruptPayload(
                            type="ask_user_question",
                            question=args.get("question", ""),
                            options=args.get("options", ["Option A", "Option B", "Custom answer"]),
                        )
                    elif name == "confirm_topic":
                        return InterruptPayload(
                            type="confirm_topic",
                            topic_name=args.get("topic_name", "Research Topic"),
                            generated_content=args.get("generated_content", ""),
                        )

            # Case B: String representation parsing fallback
            val_str = str(val)
            if "confirm_topic" in val_str.lower() or "confirmation request" in val_str.lower():
                return InterruptPayload(
                    type="confirm_topic",
                    topic_name="Confirmation Topic",
                    generated_content=val_str,
                )
            else:
                return InterruptPayload(
                    type="ask_user_question",
                    question=val_str,
                    options=["Option A", "Option B", "Custom answer"],
                )

    return None


def _extract_research_brief(result: Any, state: Any) -> Optional[ResearchBrief]:
    """Extracts structured ResearchBrief from invocation result or state values."""
    if isinstance(result, dict) and "structured_response" in result:
        res = result["structured_response"]
        if isinstance(res, ResearchBrief):
            return res
        elif isinstance(res, dict):
            return ResearchBrief(**res)

    if hasattr(result, "structured_response"):
        res = getattr(result, "structured_response")
        if isinstance(res, ResearchBrief):
            return res
        elif isinstance(res, dict):
            return ResearchBrief(**res)

    if state and hasattr(state, "values") and isinstance(state.values, dict):
        res = state.values.get("structured_response")
        if isinstance(res, ResearchBrief):
            return res
        elif isinstance(res, dict):
            return ResearchBrief(**res)

    return None


@app.post(
    "/api/session/start",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a new Prompt Journey session with optional file and URL context injection",
)
async def start_session(
    user_query: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
):
    """Creates a new session, processes file/URL inputs to build an enriched query, and executes the agent."""
    query_str = (user_query or "").strip()
    url_str = (url or "").strip()

    file_text = None
    filename = None
    if file and file.filename:
        filename = file.filename
        try:
            file_bytes = await file.read()
            if len(file_bytes) > 0:
                file_text = extract_file_content(file_bytes, filename)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            raise HTTPException(
                status_code=400, detail=f"Failed to process file '{filename}': {str(e)}"
            )

    url_text = None
    if url_str:
        try:
            url_text = extract_url_content(url_str, max_chars=15000)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            raise HTTPException(
                status_code=422, detail=f"Failed to scrape URL '{url_str}': {str(e)}"
            )

    # Validate that at least one input channel provided non-empty content
    if not query_str and not file_text and not url_text:
        raise HTTPException(
            status_code=400,
            detail="At least one of 'user_query', 'file', or 'url' must be provided with valid content.",
        )

    session_id = f"sess_{uuid.uuid4().hex[:12]}"

    # RAG Smart Routing: large files (>RAG_THRESHOLD chars) are indexed into vector DB
    rag_collection_id = None
    rag_summary = None

    if file_text:
        if len(file_text) > RAG_THRESHOLD:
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
                print(f"[RAG Warning]: Failed to build RAG index ({e}), falling back to direct context injection.")
                rag_collection_id = None
                rag_summary = None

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
    await database.add_chat_message(
        session_id=session_id,
        role="user",
        message_type="query",
        content=enriched_query,
    )

    # Attach Langfuse CallbackHandler if configured
    meta = {
        "session_id": session_id,
        "source_filename": filename,
        "source_url": url_str if url_str else None,
        "is_rag": bool(rag_collection_id),
        "file_size_chars": len(file_text) if file_text else 0,
    }
    langfuse_handler = _create_langfuse_handler(
        session_id=session_id,
        metadata=meta,
    )
    callbacks = [langfuse_handler] if langfuse_handler else []

    set_current_session_id(session_id)
    config = {
        "configurable": {"thread_id": session_id},
        "callbacks": callbacks,
        "metadata": meta,
        "recursion_limit": CircuitBreakerConfig.DEFAULT_RECURSION_LIMIT,
    }
    input_msg = {"messages": [{"role": "user", "content": enriched_query}]}

    try:
        result = await _invoke_agent_async(input_msg, config=config)
        state = agent_instance.get_state(config)

        if state.next:
            interrupt_payload = _extract_interrupt_payload(state)
            stage = "QA" if interrupt_payload and interrupt_payload.type == "ask_user_question" else "CONFIRMATION"

            await database.update_session(
                session_id, status="interrupted", current_stage=stage
            )
            await database.add_chat_message(
                session_id=session_id,
                role="agent",
                message_type="question" if stage == "QA" else "confirmation",
                content=interrupt_payload.model_dump_json() if interrupt_payload else "Agent interrupted for input",
            )

            return SessionResponse(
                session_id=session_id,
                status="interrupted",
                stage=stage,
                interrupt=interrupt_payload,
                rag_active=bool(rag_collection_id),
            )
        else:
            brief = _extract_research_brief(result, state)
            await database.update_session(
                session_id, status="completed", current_stage="COMPLETED"
            )
            if brief:
                await database.add_chat_message(
                    session_id=session_id,
                    role="agent",
                    message_type="research_brief",
                    content=brief.model_dump_json(),
                )

            return SessionResponse(
                session_id=session_id,
                status="completed",
                stage="COMPLETED",
                research_brief=brief,
                rag_active=bool(rag_collection_id),
            )

    except GraphRecursionError as e:
        err_msg = f"Circuit Breaker Triggered: Agent reached recursion limit ({CircuitBreakerConfig.DEFAULT_RECURSION_LIMIT} steps). Runaway execution prevented."
        await database.update_session(
            session_id, status="error", current_stage="ERROR"
        )
        return SessionResponse(
            session_id=session_id,
            status="error",
            stage="ERROR",
            error=err_msg,
            rag_active=bool(rag_collection_id),
        )
    except Exception as e:
        await database.update_session(
            session_id, status="error", current_stage="ERROR"
        )
        raise HTTPException(
            status_code=500, detail=f"Agent invocation failed: {str(e)}"
        )


@app.post(
    "/api/session/{session_id}/message",
    response_model=SessionResponse,
    summary="Send user answer/feedback to active session",
)
async def send_message(session_id: str, req: MessageRequest):
    """Sends user answer to an interrupted session and resumes agent execution."""
    session = await database.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=404, detail=f"Session '{session_id}' not found."
        )

    if session["status"] == "completed":
        raise HTTPException(
            status_code=400, detail="Session is already completed."
        )

    if not req.user_answer.strip():
        raise HTTPException(
            status_code=400, detail="User answer cannot be empty."
        )

    await database.add_chat_message(
        session_id=session_id,
        role="user",
        message_type="answer",
        content=req.user_answer,
    )

    # Attach Langfuse CallbackHandler if configured
    meta = {
        "session_id": session_id,
        "turn_type": "user_response",
        "stage": session.get("current_stage"),
        "rag_collection_id": session.get("rag_collection_id"),
    }
    langfuse_handler = _create_langfuse_handler(
        session_id=session_id,
        metadata=meta,
    )
    callbacks = [langfuse_handler] if langfuse_handler else []

    set_current_session_id(session_id)
    config = {
        "configurable": {"thread_id": session_id},
        "callbacks": callbacks,
        "metadata": meta,
        "recursion_limit": CircuitBreakerConfig.DEFAULT_RECURSION_LIMIT,
    }
    input_msg = {"messages": [{"role": "user", "content": req.user_answer}]}

    try:
        result = await _invoke_agent_async(input_msg, config=config)
        state = agent_instance.get_state(config)

        if state.next:
            interrupt_payload = _extract_interrupt_payload(state)
            stage = "QA" if interrupt_payload and interrupt_payload.type == "ask_user_question" else "CONFIRMATION"

            await database.update_session(
                session_id, status="interrupted", current_stage=stage
            )
            await database.add_chat_message(
                session_id=session_id,
                role="agent",
                message_type="question" if stage == "QA" else "confirmation",
                content=interrupt_payload.model_dump_json() if interrupt_payload else "Agent interrupted for input",
            )

            return SessionResponse(
                session_id=session_id,
                status="interrupted",
                stage=stage,
                interrupt=interrupt_payload,
                rag_active=bool(session.get("rag_collection_id")),
            )
        else:
            brief = _extract_research_brief(result, state)
            await database.update_session(
                session_id, status="completed", current_stage="COMPLETED"
            )
            if brief:
                await database.add_chat_message(
                    session_id=session_id,
                    role="agent",
                    message_type="research_brief",
                    content=brief.model_dump_json(),
                )

            return SessionResponse(
                session_id=session_id,
                status="completed",
                stage="COMPLETED",
                research_brief=brief,
                rag_active=bool(session.get("rag_collection_id")),
            )

    except GraphRecursionError as e:
        err_msg = f"Circuit Breaker Triggered: Agent reached recursion limit ({CircuitBreakerConfig.DEFAULT_RECURSION_LIMIT} steps). Runaway execution prevented."
        await database.update_session(
            session_id, status="error", current_stage="ERROR"
        )
        return SessionResponse(
            session_id=session_id,
            status="error",
            stage="ERROR",
            error=err_msg,
            rag_active=bool(session.get("rag_collection_id")),
        )
    except Exception as e:
        await database.update_session(
            session_id, status="error", current_stage="ERROR"
        )
        raise HTTPException(
            status_code=500, detail=f"Agent invocation failed: {str(e)}"
        )


@app.get(
    "/api/session/{session_id}/events",
    summary="Stream real-time agent execution events via Server-Sent Events (SSE)",
)
async def stream_events(session_id: str):
    """Server-Sent Events endpoint streaming real-time agent processing progress."""
    session = await database.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=404, detail=f"Session '{session_id}' not found."
        )

    config = {"configurable": {"thread_id": session_id}}

    async def event_generator():
        yield f"event: status\ndata: {json.dumps({'session_id': session_id, 'status': 'connected'})}\n\n"
        
        # Query current state
        state = agent_instance.get_state(config)
        if state.next:
            interrupt_payload = _extract_interrupt_payload(state)
            if interrupt_payload:
                yield f"event: interrupt\ndata: {interrupt_payload.model_dump_json()}\n\n"
        elif session["status"] == "completed":
            yield f"event: complete\ndata: {json.dumps({'message': 'Session is already completed'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get(
    "/api/session/{session_id}/history",
    response_model=ChatHistoryResponse,
    summary="Get full conversation history for a session",
)
async def get_history(session_id: str):
    """Retrieves all chat messages logged for a session in chronological order."""
    session = await database.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=404, detail=f"Session '{session_id}' not found."
        )

    messages_raw = await database.get_chat_history(session_id)
    messages = [ChatMessageOut(**msg) for msg in messages_raw]

    return ChatHistoryResponse(
        session_id=session_id,
        status=session["status"],
        messages=messages,
    )


@app.get(
    "/api/session/{session_id}/status",
    response_model=SessionResponse,
    summary="Get current status and state of a session",
)
async def get_status(session_id: str):
    """Retrieves session metadata and current interrupt payload if active."""
    session = await database.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=404, detail=f"Session '{session_id}' not found."
        )

    config = {"configurable": {"thread_id": session_id}}
    state = agent_instance.get_state(config)

    interrupt_payload = _extract_interrupt_payload(state) if state.next else None
    brief = None
    if not state.next and session["status"] == "completed":
        brief = _extract_research_brief(None, state)

    return SessionResponse(
        session_id=session_id,
        status=session["status"],
        stage=session["current_stage"],
        interrupt=interrupt_payload,
        research_brief=brief,
        rag_active=bool(session.get("rag_collection_id")),
    )


# Mount Gradio UI at /ui
try:
    import gradio as gr
    from ui import create_gradio_app
    app = gr.mount_gradio_app(app, create_gradio_app(), path="/ui")
except Exception as e:
    print(f"[Warning] Could not mount Gradio UI: {e}")


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    print(f"Starting Prompt Journey API server on {host}:{port}...")
    uvicorn.run(app, host=host, port=port)


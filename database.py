import os
import sqlite3
import aiosqlite
from typing import Optional, List, Dict, Any

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_journey.db")


async def init_db(db_path: str = DB_PATH) -> None:
    """Initialize SQLite database tables if they do not exist."""
    async with aiosqlite.connect(db_path) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                user_query TEXT NOT NULL,
                source_filename TEXT,
                source_url TEXT,
                status TEXT DEFAULT 'active',
                current_stage TEXT DEFAULT 'QA',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Safe migration for pre-existing databases without source_filename / source_url
        try:
            await db.execute("ALTER TABLE sessions ADD COLUMN source_filename TEXT")
        except sqlite3.OperationalError:
            pass  # Column already exists
        try:
            await db.execute("ALTER TABLE sessions ADD COLUMN source_url TEXT")
        except sqlite3.OperationalError:
            pass  # Column already exists
        try:
            await db.execute("ALTER TABLE sessions ADD COLUMN rag_collection_id TEXT")
        except sqlite3.OperationalError:
            pass  # Column already exists

        await db.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                message_type TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            )
        """)
        try:
            await db.execute("ALTER TABLE chat_messages ADD COLUMN metadata_json TEXT")
        except sqlite3.OperationalError:
            pass  # Column already exists
        await db.commit()


async def create_session(
    session_id: str,
    user_query: str,
    source_filename: Optional[str] = None,
    source_url: Optional[str] = None,
    rag_collection_id: Optional[str] = None,
    db_path: str = DB_PATH
) -> Dict[str, Any]:
    """Create a new session record in the database."""
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """
            INSERT INTO sessions (session_id, user_query, source_filename, source_url, rag_collection_id, status, current_stage)
            VALUES (?, ?, ?, ?, ?, 'active', 'QA')
            """,
            (session_id, user_query, source_filename, source_url, rag_collection_id)
        )
        await db.commit()
    return {
        "session_id": session_id,
        "user_query": user_query,
        "source_filename": source_filename,
        "source_url": source_url,
        "rag_collection_id": rag_collection_id,
        "status": "active",
        "current_stage": "QA"
    }


async def get_session(session_id: str, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    """Retrieve session metadata by session_id."""
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)) as cursor:
            row = await cursor.fetchone()
            if row:
                return dict(row)
            return None


async def update_session(
    session_id: str,
    status: Optional[str] = None,
    current_stage: Optional[str] = None,
    rag_collection_id: Optional[str] = None,
    db_path: str = DB_PATH
) -> None:
    """Update status, current stage, and/or rag_collection_id of a session."""
    updates = []
    params = []
    if status is not None:
        updates.append("status = ?")
        params.append(status)
    if current_stage is not None:
        updates.append("current_stage = ?")
        params.append(current_stage)
    if rag_collection_id is not None:
        updates.append("rag_collection_id = ?")
        params.append(rag_collection_id)

    if not updates:
        return

    updates.append("updated_at = CURRENT_TIMESTAMP")
    params.append(session_id)
    query = f"UPDATE sessions SET {', '.join(updates)} WHERE session_id = ?"

    async with aiosqlite.connect(db_path) as db:
        await db.execute(query, tuple(params))
        await db.commit()


async def add_chat_message(
    session_id: str,
    role: str,
    message_type: str,
    content: str,
    metadata: Optional[Dict[str, Any]] = None,
    db_path: str = DB_PATH
) -> Dict[str, Any]:
    """Insert a message into chat history with optional metadata for thought/tool accordions."""
    import json
    metadata_json = json.dumps(metadata) if metadata else None
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            """
            INSERT INTO chat_messages (session_id, role, message_type, content, metadata_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, role, message_type, content, metadata_json)
        )
        message_id = cursor.lastrowid
        await db.commit()
    return {
        "id": message_id,
        "session_id": session_id,
        "role": role,
        "message_type": message_type,
        "content": content,
        "metadata": metadata
    }


async def get_chat_history(session_id: str, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieve all chat messages for a session in chronological order."""
    import json
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT id, session_id, role, message_type, content, metadata_json, timestamp FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,)
        ) as cursor:
            rows = await cursor.fetchall()
            result = []
            for row in rows:
                item = dict(row)
                meta_raw = item.pop("metadata_json", None)
                if meta_raw:
                    try:
                        item["metadata"] = json.loads(meta_raw)
                    except Exception:
                        item["metadata"] = None
                else:
                    item["metadata"] = None
                result.append(item)
            return result


async def list_all_sessions(limit: int = 50, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieve recent sessions ordered by updated_at descending."""
    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT session_id, user_query, status, current_stage, created_at, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
            (limit,)
        ) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]


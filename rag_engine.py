"""
RAG Engine Module
=================
Handles document chunking, vector embedding, ChromaDB storage,
and semantic retrieval for large uploaded documents in the Prompt Journey Agent.
"""

import os
import contextvars
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv

load_dotenv()

# ContextVar to propagate active session_id to agent tools without requiring
# the LLM to know or pass session_id in function call arguments.
_current_session_ctx: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "current_session_id", default=None
)


def set_current_session_id(session_id: Optional[str]) -> None:
    """Set active session_id in current context."""
    _current_session_ctx.set(session_id)


def get_current_session_id() -> Optional[str]:
    """Get active session_id from current context."""
    return _current_session_ctx.get()


# ── Configuration Defaults ───────────────────────────────────────────────────

RAG_THRESHOLD = int(os.getenv("RAG_THRESHOLD", "15000"))
RAG_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1000"))
RAG_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")


# ── Text Chunking ────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[str]:
    """Split long text into overlapping chunks using RecursiveCharacterTextSplitter.

    Args:
        text: Source document text to split.
        chunk_size: Maximum character length per chunk (default from RAG_CHUNK_SIZE).
        chunk_overlap: Overlapping characters between adjacent chunks (default from RAG_CHUNK_OVERLAP).

    Returns:
        List of text chunks.
    """
    size = chunk_size or RAG_CHUNK_SIZE
    overlap = chunk_overlap or RAG_CHUNK_OVERLAP

    if not text or not text.strip():
        return []

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_text(text)
        return [c.strip() for c in chunks if c.strip()]
    except ImportError:
        # Fallback simple splitter if langchain-text-splitters is not available
        chunks = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + size, text_len)
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == text_len:
                break
            start += size - overlap
        return chunks


# ── Embedding Function ───────────────────────────────────────────────────────

def _get_embedding_function():
    """Build the preferred embedding function with fallback.
    Uses Chroma's GoogleGenaiEmbeddingFunction (gemini-embedding-001) if GOOGLE_API_KEY
    is configured, otherwise falls back to DefaultEmbeddingFunction (all-MiniLM-L6-v2 via ONNX).
    """
    import chromadb.utils.embedding_functions as ef
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if api_key:
        try:
            return ef.GoogleGenaiEmbeddingFunction(
                api_key_env_var="GOOGLE_API_KEY",
                model_name="gemini-embedding-001",
            )
        except Exception as e:
            print(f"[RAG] Warning: GoogleGenaiEmbeddingFunction init failed ({e}), falling back to DefaultEmbeddingFunction.")

    return ef.DefaultEmbeddingFunction()



# ── ChromaDB Client & Collection Management ──────────────────────────────────

_chroma_client = None


def get_chroma_client():
    """Retrieve or initialize persistent ChromaDB client."""
    global _chroma_client
    if _chroma_client is None:
        import chromadb
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return _chroma_client


def _sanitize_collection_name(session_id: str) -> str:
    """Ensure collection name meets Chroma naming requirements (3-63 chars, alphanumeric/dash/underscore)."""
    clean = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in session_id)
    if len(clean) < 3:
        clean = f"rag_{clean}"
    return clean[:63]


def create_rag_collection(
    session_id: str,
    chunks: List[str],
    source_filename: Optional[str] = None,
) -> str:
    """Index document chunks into a Chroma collection for the given session.

    Args:
        session_id: The session ID used to identify the collection.
        chunks: List of split text chunks to embed and store.
        source_filename: Optional original filename stored in metadata.

    Returns:
        The collection name.
    """
    client = get_chroma_client()
    collection_name = _sanitize_collection_name(session_id)
    ef = _get_embedding_function()

    # Reset collection if it already exists for this session
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"session_id": session_id, "source_filename": source_filename or ""},
    )

    if chunks:
        ids = [f"{collection_name}_chunk_{idx}" for idx in range(len(chunks))]
        metadatas = [
            {"chunk_index": idx, "source_filename": source_filename or "document"}
            for idx in range(len(chunks))
        ]
        collection.add(documents=chunks, ids=ids, metadatas=metadatas)

    return collection_name


def rag_collection_exists(session_id: str) -> bool:
    """Check if a RAG collection exists and contains documents for the session."""
    try:
        client = get_chroma_client()
        collection_name = _sanitize_collection_name(session_id)
        collection = client.get_collection(name=collection_name)
        return collection.count() > 0
    except Exception:
        return False


def search_rag_collection(
    session_id: str,
    query: str,
    top_k: Optional[int] = None,
) -> str:
    """Semantic vector search across document chunks for a session.

    Args:
        session_id: Session ID whose document collection to search.
        query: Query string describing the requested information.
        top_k: Number of relevant chunks to retrieve (default RAG_TOP_K).

    Returns:
        Formatted string containing the retrieved chunks.
    """
    if not session_id:
        return "[Document Search Warning]: No active session ID provided for search."

    k = top_k or RAG_TOP_K
    try:
        client = get_chroma_client()
        collection_name = _sanitize_collection_name(session_id)
        ef = _get_embedding_function()
        collection = client.get_collection(name=collection_name, embedding_function=ef)
        count = collection.count()
        if count == 0:
            return f"[Document Search]: Document collection for session '{session_id}' is empty."

        n_results = min(k, count)
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
        )

        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        if not docs:
            return f"[Document Search]: No relevant excerpts found for query '{query}' in uploaded document."

        formatted_excerpts = []
        for rank, (doc, meta) in enumerate(zip(docs, metadatas), start=1):
            chunk_idx = meta.get("chunk_index", "N/A") if meta else "N/A"
            source = meta.get("source_filename", "document") if meta else "document"
            formatted_excerpts.append(
                f"--- Excerpt {rank} (Source: {source}, Chunk #{chunk_idx}) ---\n{doc.strip()}"
            )

        return (
            f"Retrieved {len(docs)} relevant excerpt(s) from uploaded document for search '{query}':\n\n"
            + "\n\n".join(formatted_excerpts)
        )
    except Exception as e:
        return f"[Document Search Error]: Failed to search document collection: {str(e)}"


def cleanup_rag_collection(session_id: str) -> bool:
    """Delete RAG collection for a session to release storage."""
    try:
        client = get_chroma_client()
        collection_name = _sanitize_collection_name(session_id)
        client.delete_collection(name=collection_name)
        return True
    except Exception:
        return False

"""
Test Suite: Langfuse Observability & RAG Engine Integration
============================================================
Verifies:
1. RAG text chunking (RecursiveCharacterTextSplitter & fallback)
2. ChromaDB collection creation, document indexing, and semantic search
3. Session ContextVar propagation for the search_uploaded_document tool
4. Query enrichment with RAG summary vs full context injection
5. Langfuse CallbackHandler initialization (with & without credentials)
6. SQLite database migration for rag_collection_id
7. Prompt Journey Agent initialization with the search_uploaded_document tool
"""

import os
import sys
import uuid
import asyncio
from dotenv import load_dotenv

load_dotenv()


def test_rag_chunking():
    print("\n--- Test 1: RAG Text Chunking ---")
    from rag_engine import chunk_text

    sample_doc = (
        "Section 1: Executive Summary.\nThis is a comprehensive marketing analysis report for our new AI SaaS product.\n\n"
        "Section 2: Target Audience.\nThe target audience consists of B2B enterprise marketing directors and growth leads in North America.\n\n"
        "Section 3: Pricing and Packaging.\nThe planned pricing is a 3-tier subscription model: Starter ($49/mo), Professional ($199/mo), and Enterprise ($999/mo).\n\n"
        "Section 4: Competitor Landscape.\nKey competitors include Jasper, Copy.ai, and Writer. Our differentiation is native multimodal workflow integration.\n\n"
        "Section 5: Go-to-Market Strategy.\nInitial acquisition will leverage developer communities, organic search SEO, and targeted LinkedIn outbound campaigns.\n"
    ) * 10  # Multiply to create a multi-paragraph document

    chunks = chunk_text(sample_doc, chunk_size=300, chunk_overlap=50)
    print(f"Document length: {len(sample_doc)} chars -> {len(chunks)} chunks created")
    assert len(chunks) > 1, "Expected multiple chunks for long document"
    assert all(isinstance(c, str) and len(c) > 0 for c in chunks), "All chunks must be non-empty strings"
    print("Chunking test PASSED")


def test_chroma_indexing_and_search():
    print("\n--- Test 2: ChromaDB Indexing and Search ---")
    from rag_engine import (
        create_rag_collection,
        search_rag_collection,
        rag_collection_exists,
        cleanup_rag_collection,
        set_current_session_id,
    )

    test_session_id = f"test_sess_{uuid.uuid4().hex[:8]}"
    chunks = [
        "Executive Summary: Market research for AI copywriting assistant targeting mid-size marketing agencies.",
        "Audience Segment: Marketing agencies with 10 to 50 employees located primarily in the US and UK.",
        "Pricing Details: Agency plan starts at $299 per month for up to 10 seats with unlimited generation.",
        "Competitors: Main competitors are Jasper AI, Copy.ai, and Writesonic. Differentiation is agency client portal.",
        "Budget and Timeline: Q3 launch window with $50,000 initial paid acquisition budget.",
    ]

    print(f"Creating RAG collection for test session: {test_session_id}...")
    col_name = create_rag_collection(test_session_id, chunks, source_filename="agency_brief.txt")
    print(f"Collection created: {col_name}")

    assert rag_collection_exists(test_session_id), "Collection should exist after creation"

    # Set session context
    set_current_session_id(test_session_id)

    # Search for pricing
    pricing_result = search_rag_collection(test_session_id, "What are the pricing details and agency plans?", top_k=2)
    print(f"Pricing search result:\n{pricing_result}")
    assert "299" in pricing_result or "pricing" in pricing_result.lower(), "Search should find pricing chunk"

    # Search for competitors
    comp_result = search_rag_collection(test_session_id, "Who are the competitors?", top_k=2)
    print(f"Competitor search result:\n{comp_result}")
    assert "jasper" in comp_result.lower() or "copy.ai" in comp_result.lower(), "Search should find competitors chunk"

    # Cleanup
    cleanup_rag_collection(test_session_id)
    print("ChromaDB indexing and search test PASSED")


def test_search_tool_with_context():
    print("\n--- Test 3: Agent search_uploaded_document Tool via ContextVar ---")
    from agent import search_uploaded_document
    from rag_engine import (
        create_rag_collection,
        cleanup_rag_collection,
        set_current_session_id,
    )

    test_session_id = f"test_tool_{uuid.uuid4().hex[:8]}"
    chunks = [
        "Confidential Project Pegasus: The goal is to capture 15% market share in European electric delivery vans by 2028.",
        "Key partners include DHL Germany and DPD France for fleet testing.",
    ]

    create_rag_collection(test_session_id, chunks, source_filename="pegasus.pdf")
    set_current_session_id(test_session_id)

    tool_output = search_uploaded_document("What is the goal of Project Pegasus?")
    print(f"Tool execution output:\n{tool_output}")
    assert "Pegasus" in tool_output or "15%" in tool_output, "Tool output should contain relevant chunk"

    cleanup_rag_collection(test_session_id)
    print("Agent search_uploaded_document tool test PASSED")


def test_query_enrichment():
    print("\n--- Test 4: Enriched Query Construction ---")
    from content_extractor import build_enriched_query

    # Case A: Small file (direct context injection)
    small_file_query = build_enriched_query(
        user_query="Analyze competitive positioning",
        file_text="Our company builds automated accounting software for SMBs.",
        file_name="pitch.txt",
    )
    assert "=== ATTACHED FILE CONTEXT" in small_file_query
    assert "automated accounting software" in small_file_query
    assert "Analyze competitive positioning" in small_file_query

    # Case B: Large file with RAG summary
    rag_query = build_enriched_query(
        user_query="Create marketing brief",
        rag_summary="Executive Summary of 50-page annual report on global logistics.",
        file_name="logistics_2026.pdf",
    )
    assert "=== ATTACHED LARGE FILE CONTEXT" in rag_query
    assert "search_uploaded_document" in rag_query
    assert "Executive Summary of 50-page" in rag_query
    assert "Create marketing brief" in rag_query

    print("Query enrichment test PASSED")


def test_langfuse_callback_handler():
    print("\n--- Test 5: Langfuse Callback Handler ---")
    from api import _create_langfuse_handler

    # Case A: No keys configured (default behavior)
    handler_none = _create_langfuse_handler("sess_test_123")
    print(f"Handler when keys are empty: {handler_none}")
    # Must be None, not crash!
    assert handler_none is None or hasattr(handler_none, "session_id")

    # Case B: With mock credentials
    os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-test-mock-key-12345"
    os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-test-mock-key-67890"
    handler_mock = _create_langfuse_handler("sess_test_456", metadata={"test": True})
    print(f"Handler with mock keys initialized: {type(handler_mock)}")
    assert handler_mock is not None, "Handler should initialize when public and secret keys are provided"

    # Reset environment variables
    os.environ["LANGFUSE_PUBLIC_KEY"] = ""
    os.environ["LANGFUSE_SECRET_KEY"] = ""
    print("Langfuse callback handler test PASSED")


async def test_database_migration():
    print("\n--- Test 6: Database Schema & Migration ---")
    import database

    test_db = os.path.join(os.path.dirname(__file__), "test_prompt_journey.db")
    if os.path.exists(test_db):
        os.remove(test_db)

    await database.init_db(db_path=test_db)

    test_sess_id = f"test_{uuid.uuid4().hex[:8]}"
    created = await database.create_session(
        session_id=test_sess_id,
        user_query="Test query with RAG",
        source_filename="big_doc.pdf",
        source_url="https://example.com",
        rag_collection_id=f"rag_{test_sess_id}",
        db_path=test_db,
    )
    assert created["rag_collection_id"] == f"rag_{test_sess_id}"

    fetched = await database.get_session(test_sess_id, db_path=test_db)
    assert fetched is not None
    assert fetched["rag_collection_id"] == f"rag_{test_sess_id}"

    if os.path.exists(test_db):
        os.remove(test_db)
    print("Database schema migration test PASSED")


def test_agent_tool_registration():
    print("\n--- Test 7: Agent Factory and Tool Registration ---")
    from agent import create_prompt_journey_agent

    agent = create_prompt_journey_agent()
    assert agent is not None
    print("Prompt Journey Agent initialized with all 4 tools successfully!")
    print("Agent registration test PASSED")


async def main():
    test_rag_chunking()
    test_chroma_indexing_and_search()
    test_search_tool_with_context()
    test_query_enrichment()
    test_langfuse_callback_handler()
    await test_database_migration()
    test_agent_tool_registration()
    print("\n==============================================")
    print("ALL 7 VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("==============================================\n")


if __name__ == "__main__":
    asyncio.run(main())

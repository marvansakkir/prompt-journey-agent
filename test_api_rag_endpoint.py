"""
API Endpoint Integration Test
=============================
Tests /api/session/start with:
1. Small file upload (direct context injection mode, rag_active=False)
2. Big file upload exceeding 15,000 chars (RAG indexing mode, rag_active=True)
"""

import os
import sys
from fastapi.testclient import TestClient
from api import app

def test_api_endpoints():
    print("\n--- Testing API Endpoints with TestClient ---")
    with TestClient(app) as client:
        # 1. Test Small File (< 15K chars)
        print("Testing small file upload...")
        small_content = b"Small project file: We are researching AI marketing automation for freelance writers."
        response_small = client.post(
            "/api/session/start",
            data={"user_query": "Identify target persona for freelance marketing tool"},
            files={"file": ("small_doc.txt", small_content, "text/plain")},
        )
        print(f"Small file start response status: {response_small.status_code}")
        assert response_small.status_code == 201, f"Expected 201, got {response_small.status_code}: {response_small.text}"
        data_small = response_small.json()
        print(f"Session ID: {data_small['session_id']}, Stage: {data_small['stage']}, RAG Active: {data_small.get('rag_active')}")
        assert data_small.get("rag_active") is False, "Small file should have rag_active=False"

        # 2. Test Big File (> 15K chars)
        print("\nTesting big file upload (>15,000 characters)...")
        big_content = (
            b"Enterprise Market Research Whitepaper.\n"
            b"Section 1: The Global SaaS Landscape and competitive positioning.\n"
            b"Section 2: Pricing structures and customer churn in tier 1 markets.\n"
            b"Section 3: Key customer requirements and enterprise feature expectations.\n\n"
        ) * 100  # ~22,000 characters

        print(f"Big file size: {len(big_content)} bytes")
        response_big = client.post(
            "/api/session/start",
            data={"user_query": "Synthesize the core market requirements from the whitepaper"},
            files={"file": ("enterprise_whitepaper.txt", big_content, "text/plain")},
        )
        print(f"Big file start response status: {response_big.status_code}")
        assert response_big.status_code == 201, f"Expected 201, got {response_big.status_code}: {response_big.text}"
        data_big = response_big.json()
        print(f"Session ID: {data_big['session_id']}, Stage: {data_big['stage']}, RAG Active: {data_big.get('rag_active')}")
        assert data_big.get("rag_active") is True, "Big file should have rag_active=True"
        assert data_big.get("interrupt") is not None, "Agent should produce clarifying question"

        # 3. Test sending a message to the big file session
        session_id = data_big["session_id"]
        print(f"\nTesting send_message to session {session_id}...")
        response_msg = client.post(
            f"/api/session/{session_id}/message",
            json={"user_answer": "Focus primarily on enterprise marketing teams with 50+ members."},
        )
        print(f"Send message response status: {response_msg.status_code}")
        assert response_msg.status_code == 200, f"Expected 200, got {response_msg.status_code}: {response_msg.text}"
        data_msg = response_msg.json()
        print(f"Resumed Session ID: {data_msg['session_id']}, Stage: {data_msg['stage']}, RAG Active: {data_msg.get('rag_active')}")
        assert data_msg.get("rag_active") is True

        print("\nALL API ENDPOINT INTEGRATION TESTS PASSED!")

if __name__ == "__main__":
    test_api_endpoints()

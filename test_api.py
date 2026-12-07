import unittest
import os
import asyncio
from fastapi.testclient import TestClient
from api import app
import database


class TestPromptJourneyAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Set up database tables and FastAPI TestClient."""
        asyncio.run(database.init_db())

    def test_start_session_validation(self):
        """Test that starting a session with empty query/file/url returns 400 Bad Request."""
        with TestClient(app) as client:
            response = client.post("/api/session/start", data={"user_query": "   "})
            self.assertEqual(response.status_code, 400)
            self.assertIn("detail", response.json())

    def test_nonexistent_session(self):
        """Test fetching status or history for a non-existent session returns 404."""
        with TestClient(app) as client:
            response = client.get("/api/session/nonexistent_123/status")
            self.assertEqual(response.status_code, 404)

            response = client.get("/api/session/nonexistent_123/history")
            self.assertEqual(response.status_code, 404)

    def test_start_session_success_form(self):
        """Test starting a valid session with form data creates session_id and returns interrupted state."""
        with TestClient(app) as client:
            response = client.post(
                "/api/session/start",
                data={"user_query": "I want to launch a B2B productivity app in US"}
            )
            self.assertEqual(response.status_code, 201)
            data = response.json()
            
            self.assertIn("session_id", data)
            self.assertTrue(data["session_id"].startswith("sess_"))
            self.assertEqual(data["status"], "interrupted")
            self.assertIn(data["stage"], ["QA", "CONFIRMATION"])
            self.assertIsNotNone(data["interrupt"])
            self.assertIn(data["interrupt"]["type"], ["ask_user_question", "confirm_topic"])

            session_id = data["session_id"]

            # Verify GET /status
            status_resp = client.get(f"/api/session/{session_id}/status")
            self.assertEqual(status_resp.status_code, 200)
            self.assertEqual(status_resp.json()["session_id"], session_id)

            # Verify GET /history
            hist_resp = client.get(f"/api/session/{session_id}/history")
            self.assertEqual(hist_resp.status_code, 200)
            hist_data = hist_resp.json()
            self.assertEqual(hist_data["session_id"], session_id)
            self.assertGreaterEqual(len(hist_data["messages"]), 2)

    def test_start_session_with_file_upload(self):
        """Test starting a session with a text file attached."""
        with TestClient(app) as client:
            file_content = b"Market Research Brief:\nProduct: AI Email Assistant for Sales teams.\nTarget: B2B SaaS reps in EU."
            response = client.post(
                "/api/session/start",
                data={"user_query": "Analyze competitive landscape for this product"},
                files={"file": ("research_brief.txt", file_content, "text/plain")}
            )
            self.assertEqual(response.status_code, 201)
            data = response.json()
            self.assertIn("session_id", data)

            # Check DB record directly to verify source_filename metadata was saved
            session_db = asyncio.run(database.get_session(data["session_id"]))
            self.assertIsNotNone(session_db)
            self.assertEqual(session_db["source_filename"], "research_brief.txt")
            self.assertIn("ATTACHED FILE CONTEXT", session_db["user_query"])

    def test_flexible_input_modes(self):
        """Test all input combinations: file-only, query+file, and empty validation."""
        with TestClient(app) as client:
            # 1. Empty validation (all 3 empty -> 400)
            empty_resp = client.post("/api/session/start", data={"user_query": ""})
            self.assertEqual(empty_resp.status_code, 400)
            self.assertIn("At least one", empty_resp.json()["detail"])

            # 2. File-only (no user_query typed, only attached file)
            file_bytes = b"Standalone research document about SaaS CRM pricing in US."
            file_only_resp = client.post(
                "/api/session/start",
                data={"user_query": ""},
                files={"file": ("crm_brief.txt", file_bytes, "text/plain")}
            )
            self.assertEqual(file_only_resp.status_code, 201)
            file_sess_id = file_only_resp.json()["session_id"]
            sess_db = asyncio.run(database.get_session(file_sess_id))
            self.assertEqual(sess_db["source_filename"], "crm_brief.txt")
            self.assertIn("ATTACHED FILE CONTEXT", sess_db["user_query"])

            # 3. Query + File combination
            combo_resp = client.post(
                "/api/session/start",
                data={"user_query": "Compare with Salesforce"},
                files={"file": ("crm_brief.txt", file_bytes, "text/plain")}
            )
            self.assertEqual(combo_resp.status_code, 201)
            combo_sess_id = combo_resp.json()["session_id"]
            combo_db = asyncio.run(database.get_session(combo_sess_id))
            self.assertEqual(combo_db["source_filename"], "crm_brief.txt")
            self.assertIn("--- USER MARKETING RESEARCH QUERY ---", combo_db["user_query"])
            self.assertIn("Compare with Salesforce", combo_db["user_query"])

    def test_sse_events_endpoint(self):
        """Test GET /api/session/{session_id}/events returns text/event-stream content."""
        with TestClient(app) as client:
            start_resp = client.post(
                "/api/session/start",
                data={"user_query": "Testing SSE streaming endpoint query"}
            )
            self.assertEqual(start_resp.status_code, 201)
            session_id = start_resp.json()["session_id"]

            events_resp = client.get(f"/api/session/{session_id}/events")
            self.assertEqual(events_resp.status_code, 200)
            self.assertTrue("text/event-stream" in events_resp.headers.get("content-type", ""))


if __name__ == "__main__":
    unittest.main()

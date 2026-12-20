import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from starlette.testclient import TestClient

from pneuma_seeker.agents.base import AgentRun
from pneuma_seeker.config import Config
from pneuma_seeker.server.app import PneumaSeekerServer, build_app
from pneuma_seeker.web import chats

CSV = "id,status,amount\n" + "\n".join(f"{i},{'ok' if i % 4 else 'cancelled'},{i * 10}" for i in range(1, 21)) + "\n"


class FakeAgent:
    """Stands in for the Conductor: logs one probe and answers through the session."""

    def __init__(self, server):
        self.server = server

    def run(self, prompt, mcp_url, token, system=""):
        session = self.server.session_for(token, "conductor")
        self.server.conductor.call(session, "list_tables", {"dataset": "shop"})
        self.server.conductor.call(session, "set_information_needs", {"needs": ["Which orders are valid?"]})
        session.answer = "150 orders" if "Earlier in this chat" not in prompt else "still 150"
        return AgentRun(ok=True, final_text=session.answer)


class WebTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        config = Config()
        config.STATE_ROOT = self.tmp / "state"
        config.DESCRIPTIONS_FILE = ""
        self.server = PneumaSeekerServer(config, materializer=lambda *a: "filled")
        self.client = TestClient(build_app(self.server))
        self.client.__enter__()
        self.addCleanup(lambda: (self.client.__exit__(None, None, None), shutil.rmtree(self.tmp, ignore_errors=True)))

    def login(self, email, password="password123"):
        self.client.post("/api/auth/register", json={"email": email, "password": password})
        token = self.client.post("/api/auth/login", json={"email": email, "password": password}).json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def test_the_first_user_is_an_admin_and_others_see_only_the_datasets_they_are_given(self):
        admin = self.login("admin@example.com")
        self.assertTrue(self.client.get("/api/auth/me", headers=admin).json()["is_admin"])
        reply = self.client.put("/api/datasets/shop/upload/orders.csv?create=true", content=CSV, headers=admin)
        self.assertEqual(reply.status_code, 200, reply.text)
        user = self.login("user@example.com")
        self.assertFalse(self.client.get("/api/auth/me", headers=user).json()["is_admin"])
        self.assertEqual(self.client.get("/api/datasets", headers=user).json()["datasets"], [])
        self.assertEqual(self.client.get("/api/auth/users", headers=user).status_code, 403)
        user_id = self.client.get("/api/auth/me", headers=user).json()["user_id"]
        self.client.patch(f"/api/auth/users/{user_id}", json={"datasets": ["shop"]}, headers=admin)
        self.assertEqual([d["name"] for d in self.client.get("/api/datasets", headers=user).json()["datasets"]], ["shop"])
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)

    def test_an_uploaded_dataset_can_be_browsed(self):
        admin = self.login("admin@example.com")
        self.client.put("/api/datasets/shop/upload/orders.csv?create=true", content=CSV, headers=admin)
        info = self.client.get("/api/datasets", headers=admin).json()["datasets"][0]
        self.assertEqual((info["name"], info["connector_type"], info["is_local"]), ("shop", "csv_dir", True))
        self.assertEqual(self.client.get("/api/datasets/shop/tables", headers=admin).json()["tables"], ["orders"])
        page = self.client.get("/api/datasets/shop/query?table_id=orders&limit=5&search=cancelled", headers=admin).json()
        self.assertEqual(page["total_count"], 5)
        self.assertEqual(page["columns"], ["id", "status", "amount"])
        self.client.put("/api/datasets/shop/description", json={"description": "Orders."}, headers=admin)
        self.assertEqual(self.client.get("/api/datasets/shop/description", headers=admin).json()["description"], "Orders.")

    def test_a_chat_streams_its_steps_keeps_its_history_and_continues(self):
        admin = self.login("admin@example.com")
        self.client.put("/api/datasets/shop/upload/orders.csv?create=true", content=CSV, headers=admin)
        with mock.patch.object(chats, "make_agent", lambda config: FakeAgent(self.server)):
            reply = self.client.post("/api/chat/", json={"chat_id": "chat-0001", "message": "How many valid orders?"},
                                     headers=admin)
            events = [json.loads(line) for line in reply.text.splitlines()]
            self.assertEqual([e["sender"] for e in events], ["log", "log", "assistant", "done"])  # one log line per tool call
            self.assertEqual(events[2]["text"], "150 orders")
            reply = self.client.post("/api/chat/", json={"chat_id": "chat-0001", "message": "And now?"}, headers=admin)
            self.assertIn("still 150", reply.text)
        history = self.client.get("/api/chat/chat-0001/history", headers=admin).json()["messages"]
        self.assertEqual([m["role"] for m in history], ["user", "assistant", "user", "assistant"])
        chats_listed = self.client.get("/api/chat/sessions", headers=admin).json()["chats"]
        self.assertEqual(chats_listed[0]["title"], "How many valid orders?")
        state = self.client.get("/api/chat/chat-0001/state", headers=admin).json()
        self.assertEqual(state["state"]["information_needs"][0]["text"], "Which orders are valid?")
        other = self.login("other@example.com")
        self.assertEqual(self.client.get("/api/chat/chat-0001/history", headers=other).status_code, 404)
        self.assertEqual(self.client.delete("/api/chat/chat-0001", headers=admin).status_code, 200)
        self.assertEqual(self.client.get("/api/chat/sessions", headers=admin).json()["chats"], [])

    def test_a_saved_chat_is_read_back_after_a_restart(self):
        admin = self.login("admin@example.com")
        self.client.put("/api/datasets/shop/upload/orders.csv?create=true", content=CSV, headers=admin)
        with mock.patch.object(chats, "make_agent", lambda config: FakeAgent(self.server)):
            self.client.post("/api/chat/", json={"chat_id": "chat-0002", "message": "How many?"}, headers=admin)
        restarted = PneumaSeekerServer(self.server.config, materializer=lambda *a: "filled")
        session = restarted.sessions.get("chat-0002")
        self.assertEqual(session.messages[-1]["content"], "150 orders")
        self.assertEqual(session.needs.needs[1].text, "Which orders are valid?")


if __name__ == "__main__":
    unittest.main()

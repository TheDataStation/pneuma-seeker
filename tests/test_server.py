import asyncio
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from pneuma_seeker.config import Config
from pneuma_seeker.server.app import PneumaSeekerServer, build_app

from test_conductor_tools import ORDERS, fill_orders


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url: str, body: dict) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


class ServerTestCase(unittest.TestCase):
    """Starts the server over HTTP; tests reach it through an MCP client, as an agent does."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        config = Config()
        config.STATE_ROOT = cls.tmp / "state"
        folder = cls.tmp / "data" / "shop"
        folder.mkdir(parents=True)
        (folder / "orders.csv").write_text(ORDERS)
        cls.seeker = PneumaSeekerServer(config, fill_orders)
        cls.seeker.catalog.register("shop", "csv_dir", {"path": str(folder)})
        cls.port = free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.uvicorn = uvicorn.Server(uvicorn.Config(build_app(cls.seeker), host="127.0.0.1", port=cls.port, log_level="warning"))
        threading.Thread(target=cls.uvicorn.run, daemon=True).start()
        for _ in range(100):
            if cls.uvicorn.started:
                break
            time.sleep(0.05)

    @classmethod
    def tearDownClass(cls):
        cls.uvicorn.should_exit = True
        time.sleep(0.3)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def session_calls(self, url: str, token: str, calls: list[tuple[str, dict]]) -> tuple[list[str], list[str]]:
        async def go():
            async with streamablehttp_client(url, headers={"Authorization": f"Bearer {token}"}) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = [t.name for t in (await session.list_tools()).tools]
                    texts = []
                    for name, args in calls:
                        result = await session.call_tool(name, args)
                        texts.append(result.content[0].text)
                    return tools, texts
        return asyncio.run(go())



class ServerTests(ServerTestCase):
    def test_a_chat_runs_through_the_conductor_endpoint(self):
        chat = post(f"{self.base}/chats", {"datasets": ["shop"], "question": "Total of valid orders?"})
        tools, texts = self.session_calls(chat["conductor_url"], chat["token"], [
            ("list_tables", {"dataset": "shop"}),
            ("set_information_needs", {"needs": ["Which orders are valid?"]}),
            ("probe", {"information_need": 1, "code": 'result = sql(\'SELECT status, count(*) AS n FROM shop."orders" GROUP BY 1 ORDER BY 1\')'}),
            ("define_state", {"T": {"orders_ok": ["id", "amount"]},
                              "column_descriptions": {"orders_ok": {"id": "order", "amount": "amount"}},
                              "column_sources": {"orders_ok": {"id": ["shop.orders.id"], "amount": ["shop.orders.amount"]}},
                              "S": "result = tables['orders_ok']['amount'].sum()",
                              "readings": {"1": "status ok marks a valid order"}}),
            ("answer", {"text": "too early"}),
            ("materialize", {}),
            ("answer", {"text": "180000"}),
        ])
        self.assertEqual(sorted(tools), sorted(["list_accessible_datasets", "list_tables", "discover_tables", "set_information_needs",
                                                "probe", "define_state", "materialize", "read_result", "answer"]))
        self.assertIn("cancelled | 20", texts[2])
        self.assertTrue(texts[4].startswith("Refused: S has not run on the current T and S yet"))
        self.assertIn("180000", texts[5])
        with urllib.request.urlopen(f"{self.base}/chats/{chat['chat_id']}") as response:
            saved = json.loads(response.read())
        self.assertEqual(saved["answer"], "180000")
        self.assertEqual(len(saved["events"]), 7)  # one call per step

    def test_a_wrong_token_is_not_authorized(self):
        chat = post(f"{self.base}/chats", {"datasets": ["shop"]})
        _, texts = self.session_calls(chat["conductor_url"], "not-the-token", [("list_accessible_datasets", {})])
        self.assertTrue(texts[0].startswith("Not authorized"))

    def test_unknown_datasets_are_refused(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            post(f"{self.base}/chats", {"datasets": ["nope"]})
        self.assertEqual(error.exception.code, 400)


if __name__ == "__main__":
    unittest.main()

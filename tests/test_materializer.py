import asyncio
import json
import os
import sys
import threading
import unittest
import urllib.request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from pneuma_seeker.agents.claude_code import AgentRun, ClaudeCodeAgent, parse_stream
from pneuma_seeker.config import Config
from pneuma_seeker.server.app import PneumaSeekerServer
from pneuma_seeker.tools.materializer import AgentMaterializer, MaterializerTools, task_text

from test_conductor_tools import ConductorToolsTestCase
from test_server import ServerTestCase, post

TASK = {"T": {"orders_ok": ["id", "amount"]},
        "column_descriptions": {"orders_ok": {"id": "order id", "amount": "order amount"}},
        "column_sources": {"orders_ok": {"id": ["shop.orders.id"], "amount": ["shop.orders.amount"]}}}
FILL = "save(sql(\"SELECT id, amount FROM shop.orders WHERE status = 'ok'\"), 'orders_ok')"


class MaterializerToolTests(ConductorToolsTestCase):
    def setUp(self):
        super().setUp()
        self.mtools = MaterializerTools(self.config, self.workspaces, self.sessions, self.tools.discovery)
        self.workspaces.get("chat1").attach("shop")

    def mcall(self, tool, **args):
        return self.mtools.call(self.session, tool, args)

    def test_nothing_to_do_without_a_task(self):
        ok, text = self.mcall("run_python", code="x = 1")
        self.assertFalse(ok)
        self.assertIn("nothing to materialize", text)

    def test_the_task_is_given_in_the_prompt_with_the_source_schemas(self):
        text = task_text(self.tools.discovery, TASK)
        self.assertIn("  - amount: order amount (from shop.orders.amount)", text)
        self.assertIn('shop."orders"', text)
        self.assertIn("  - status (VARCHAR)", text)  # the source table's schema

    def test_the_task_says_which_rows_a_view_holds(self):
        text = task_text(self.tools.discovery, {**TASK, "view_descriptions": {"orders_ok": "Orders with status ok."}})
        self.assertIn('"orders_ok": Orders with status ok.', text)

    def test_runs_report_what_is_still_to_do(self):
        self.session.materializer_task = TASK
        ok, text = self.mcall("run_python", code="x = 1")
        self.assertIn("Still to do: orders_ok was not created", text)
        ok, text = self.mcall("run_python", code=FILL)
        self.assertTrue(ok, text)
        self.assertIn("All views of T now exist", text)
        ok, text = self.mcall("run_python", code="result = sql('SELECT count(*) AS n FROM orders_ok')")
        self.assertIn("180", text)
        ok, text = self.mcall("run_python", code="import pandas\nsave(pandas.DataFrame({'x': [1]}), 'scratch')")
        self.assertTrue(ok, text)
        ok, text = self.mcall("run_python", code="sql('DROP TABLE orders_ok')")
        self.assertFalse(ok)
        self.assertIn("sql() only reads data", text)  # views are written with save() only
        ok, text = self.mcall("run_python", code="print('rows:', len(sql('SELECT * FROM orders_ok')))")
        self.assertIn("Printed:\nrows: 180", text)  # what the code prints comes back
        self.assertFalse(self.mcall("finish", report="done")[0])  # no finish tool: the last message is the report


class ThreadedAgent:
    """Stands in for the Materializer agent: calls the Materializer tools from another thread, as MCP calls arrive."""

    def __init__(self, server):
        self.server = server
        self.tokens = []

    def run(self, prompt, mcp_url, token, system=""):
        self.tokens.append(token)
        session = self.server.session_for(token, "materializer")

        def work():
            self.server.materializer.call(session, "run_python", {"code": FILL})

        t = threading.Thread(target=work)
        t.start()
        t.join(timeout=10)
        self.prompt = prompt
        return AgentRun(ok=not t.is_alive(), final_text="Kept the ok orders.", turns=2, cost_usd=0.01)


class AgentMaterializerTests(ConductorToolsTestCase):
    def setUp(self):
        super().setUp()
        self.workspaces.close_all()  # the server opens the chats' workspaces itself
        self.server = PneumaSeekerServer(self.config)
        self.workspaces, self.tools = self.server.workspaces, self.server.conductor
        self.session = self.server.sessions.create("chat2", ["shop"])

    def test_materialize_waits_for_the_agent_without_holding_the_session(self):
        server = self.server
        agent = ThreadedAgent(server)
        self.tools.materializer = AgentMaterializer(server, agent)
        self.settle_all()
        self.define()
        ok, text = self.call("materialize")
        self.assertTrue(ok, text)
        self.assertIn("Materializer's report: Kept the ok orders.", text)
        self.assertIn("180000", text)  # S ran once T was filled
        self.assertNotIn(agent.tokens[0], server.tokens)  # revoked once the agent ended
        self.assertEqual(self.session.agent_runs[0]["role"], "materializer")
        self.assertEqual(self.session.agent_runs[0]["cost_usd"], 0.01)
        self.assertIsNone(self.session.materializer_task)
        self.assertIn("Materialize these views (T):", agent.prompt)  # the task comes in the prompt


class HTTPAgent:
    """Stands in for the Materializer agent over HTTP: an MCP client on the Materializer endpoint."""

    def run(self, prompt, mcp_url, token, system=""):
        async def go():
            async with streamablehttp_client(mcp_url, headers={"Authorization": f"Bearer {token}"}) as (r, w, _):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    tools = sorted(t.name for t in (await s.list_tools()).tools)
                    await s.call_tool("run_python", {"code": FILL})
                    return f"Kept the ok orders. Tools: {tools}"
        text = asyncio.run(go())
        return AgentRun(ok=True, final_text=text)


class MaterializerEndpointTests(ServerTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.seeker.config.SEEKER_URL = cls.base
        cls.seeker.conductor.materializer = AgentMaterializer(cls.seeker, HTTPAgent())

    def test_materialize_starts_an_agent_that_sees_only_the_materializer_tools(self):
        chat = post(f"{self.base}/chats", {"datasets": ["shop"]})
        _, texts = self.session_calls(chat["conductor_url"], chat["token"], [
            ("list_tables", {"dataset": "shop"}),
            ("set_information_needs", {"needs": ["Which orders are valid?"]}),
            ("probe", {"information_need": 1, "code": 'result = sql(\'SELECT count(*) FROM shop."orders"\')'}),
            ("define_state", {"T": TASK["T"], "column_descriptions": TASK["column_descriptions"],
                              "column_sources": TASK["column_sources"],
                              "S": "result = tables['orders_ok']['amount'].sum()",
                              "readings": {"1": "status ok marks a valid order"}}),
            ("materialize", {}),
        ])
        self.assertIn("orders_ok: 180 rows", texts[4])
        self.assertIn("Tools: ['read_result', 'run_python']", texts[4])
        self.assertIn("180000", texts[4])
        with urllib.request.urlopen(f"{self.base}/chats/{chat['chat_id']}") as response:
            roles = [e["role"] for e in json.loads(response.read())["events"]]
        self.assertEqual(roles.count("materializer"), 1)  # the task is in the prompt, the report the last message


class ClaudeCodeTests(unittest.TestCase):
    def test_the_agent_gets_only_seekers_tools(self):
        config = Config()
        command = ClaudeCodeAgent(config).command("do it", "http://127.0.0.1:1/materializer/", "tok")
        self.assertEqual(command[command.index("--tools") + 1], "")
        self.assertEqual(command[command.index("--allowedTools") + 1], "mcp__seeker")
        mcp = json.loads(command[command.index("--mcp-config") + 1])
        self.assertEqual(mcp["mcpServers"]["seeker"]["headers"], {"Authorization": "Bearer tok"})
        self.assertIn("--strict-mcp-config", command)

    def test_stream_parsing(self):
        stream = "\n".join(json.dumps(e) for e in [
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "working"}]}},
            {"type": "result", "subtype": "success", "is_error": False, "result": "finished", "num_turns": 4,
             "total_cost_usd": 0.02, "modelUsage": {"m": {"inputTokens": 10, "cacheReadInputTokens": 100,
                                                          "cacheCreationInputTokens": 5, "outputTokens": 7}}},
        ])
        run = parse_stream(stream)
        self.assertTrue(run.ok)
        self.assertEqual((run.final_text, run.turns, run.cost_usd), ("finished", 4, 0.02))
        self.assertEqual(run.tokens, {"input": 115, "cached_input": 100, "cache_write": 5, "output": 7})


if __name__ == "__main__":
    unittest.main()

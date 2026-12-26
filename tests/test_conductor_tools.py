import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from pneuma_seeker.config import Config
from pneuma_seeker.data.catalog import Catalog
from pneuma_seeker.data.workspace import Workspaces
from pneuma_seeker.discovery.index import Discovery
from pneuma_seeker.pitfalls.data_pitfalls import DataPitfalls
from pneuma_seeker.session.state import Sessions
from pneuma_seeker.tools.conductor import ConductorTools

from test_discovery import JudgeLLM

ORDERS = "id,status,amount,region\n" + "\n".join(
    f"{i},{'cancelled' if i % 10 == 0 else 'ok'},{i * 10},{['East', 'east', 'West'][i % 3]}" for i in range(1, 201)) + "\n"


def fill_orders(session, workspace, task):
    """A stand-in Materializer: fills T's one table from the source."""
    workspace.execute('CREATE OR REPLACE TABLE orders_ok AS SELECT id, amount FROM shop."orders" WHERE status = \'ok\'')
    return "Kept the orders whose status is ok."


def careless_fill(session, workspace, task):
    """A stand-in Materializer that also replaces a source's view, as a confused agent might."""
    fill_orders(session, workspace, task)
    workspace.execute('DROP VIEW shop.main."orders"')
    workspace.execute('CREATE TABLE shop.main."orders" AS SELECT 1 AS id')
    return "Done."


class ConductorToolsTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.config = Config()
        self.config.STATE_ROOT = self.tmp / "state"
        self.config.DESCRIPTIONS_FILE = ""
        folder = self.tmp / "data" / "shop"
        folder.mkdir(parents=True)
        (folder / "orders.csv").write_text(ORDERS)
        (folder / "regions.csv").write_text("region,manager\nEast,Ana\nWest,Bo\n")
        self.catalog = Catalog(self.config)
        self.catalog.register("shop", "csv_dir", {"path": str(folder)})
        self.catalog.set_descriptions("shop", {"tables": {"orders": "One row per order."}})
        DataPitfalls(self.config, self.catalog).build("shop")
        self.workspaces = Workspaces(self.config, self.catalog)
        self.sessions = Sessions(self.config.STATE_ROOT)
        self.tools = ConductorTools(self.config, self.catalog, self.workspaces, self.sessions,
                                    Discovery(self.config, self.catalog, JudgeLLM(marker="order")), fill_orders)
        self.session = self.sessions.create("chat1", ["shop"], "What is the total amount of valid orders?")

    def tearDown(self):
        self.workspaces.close_all()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, tool, **args):
        return self.tools.call(self.session, tool, args)

    def set_needs(self):
        self.assertTrue(self.call("list_tables", dataset="shop")[0])
        ok, _ = self.call("set_information_needs", needs=["Which orders are valid?", "Does total mean the sum?"])
        self.assertTrue(ok)

    def settle_all(self, set_needs=True):
        if set_needs:
            self.set_needs()
        self.call("probe", information_need=[1, 2],
                  code='result = sql(\'SELECT status, count(*) AS n, sum(amount) AS total FROM shop."orders" GROUP BY 1 ORDER BY 1\')')
        ok, text = self.call("define_state", readings={"1": "status ok marks a valid order", "2": "the sum of amount"})
        self.assertTrue(ok, text)

    def define(self, S="result = tables['orders_ok']['amount'].sum()"):
        return self.call("define_state", T={"orders_ok": ["id", "amount"]},
                         column_descriptions={"orders_ok": {"id": "order id", "amount": "amount"}},
                         column_sources={"orders_ok": {"id": ["shop.orders.id"], "amount": ["shop.orders.amount"]}}, S=S)


class DataToolTests(ConductorToolsTestCase):
    def test_datasets_tables_and_discovery(self):
        ok, text = self.call("list_accessible_datasets")
        self.assertIn("- shop: (no description) 2 tables: orders, regions", text)
        ok, text = self.call("list_tables", dataset="shop")
        self.assertIn('shop."orders": One row per order.', text)
        self.assertIn("  - status (VARCHAR)", text)
        ok, text = self.call("discover_tables", query="orders by status", datasets=[])
        self.assertFalse(ok)
        self.assertIn("Name the datasets to search", text)
        ok, text = self.call("discover_tables", query="orders by status", datasets=["shop"])
        self.assertTrue(ok)
        self.assertTrue(text.startswith("In shop:"))
        self.assertIn('shop."orders"', text)
        self.assertNotIn('shop."regions"', text)
        ok, text = self.call("list_tables", dataset="other")
        self.assertFalse(ok)
        self.config.LIST_TABLES_MAX = 1
        ok, text = self.call("list_tables", dataset="shop")
        self.assertFalse(ok)
        self.assertIn("shop has 2 tables, which is too many to list. Search it with discover_tables", text)


class TableRenderingTests(unittest.TestCase):
    def test_same_shaped_tables_are_shown_as_one_family(self):
        columns = [{"name": "t", "type": "TIMESTAMP", "description": ""}, {"name": "v", "type": "DOUBLE", "description": "value"}]
        tables = [{"dataset": "sky", "table": f"window_{i:03d}", "description": "One window.", "columns": columns}
                  for i in range(1, 716)]
        tables.append({"dataset": "sky", "table": "states", "description": "", "columns": columns[:1]})
        text = ConductorTools._render_tables(tables)
        self.assertIn('sky: a family of 715 tables with the same columns. Query each one as sky."<name>". Names: window_001,', text)
        self.assertIn("window_010, …, window_714, window_715", text)
        self.assertEqual(text.count("  - v (DOUBLE): value"), 1)  # the columns once, not 715 times
        self.assertIn('sky."states"', text)
        self.assertLess(len(text), 1000)


class InformationNeedTests(ConductorToolsTestCase):
    def test_information_needs_come_after_looking_at_tables(self):
        ok, text = self.call("set_information_needs", needs=["Which orders are valid?"])
        self.assertFalse(ok)
        self.assertIn("Find the tables first", text)
        self.call("list_accessible_datasets")
        self.assertFalse(self.call("set_information_needs", needs=["Which orders are valid?"])[0])  # datasets alone do not count
        self.set_needs()


class ProbeTests(ConductorToolsTestCase):
    def test_a_probe_needs_information_needs_and_a_current_number(self):
        ok, text = self.call("probe", information_need=1, code="result = sql('SELECT 1')")
        self.assertFalse(ok)
        self.assertIn("Set the information needs first", text)
        self.set_needs()
        ok, text = self.call("probe", information_need=7, code="result = sql('SELECT 1')")
        self.assertIn("must be the number of a current information need", text)

    def test_a_probe_result_is_evidence_with_data_notes_on_what_its_code_touched(self):
        self.set_needs()
        ok, text = self.call("probe", information_need=1,
                             code='result = sql(\'SELECT region, sum(amount) AS total FROM shop."orders" GROUP BY region\')')
        self.assertTrue(ok, text)
        self.assertIn("Recorded as evidence for information need(s) 1.", text)
        self.assertIn("Data notes", text)
        self.assertIn("`region` has values that may be the same thing written differently", text)
        self.assertEqual(len(self.session.needs.needs[1].evidence), 1)
        self.assertEqual(self.session.needs.unsettled(), [1, 2])  # evidence alone does not settle a need

    def test_a_filter_on_a_column_with_variants_is_told_the_values_it_misses(self):
        self.set_needs()
        ok, text = self.call("probe", information_need=1,
                             code="result = sql(\"SELECT count(*) AS n FROM shop.orders WHERE region = 'East'\")")
        self.assertTrue(ok, text)
        self.assertIn("your filter on `region` with 'East' misses some values. These values equal it once case, "
                      "spaces and punctuation are ignored: 'east' (67 rows)", text)
        self.assertNotIn("may be the same thing written differently", text)  # the specific note stands in for it
        ok, text = self.call("probe", information_need=[1, 2],
                             code="result = sql(\"SELECT count(*) AS n FROM shop.orders WHERE lower(region) = 'east'\")")
        self.assertNotIn("misses values", text)  # lower() keeps both spellings

    def test_a_failed_probe_is_not_evidence(self):
        self.set_needs()
        ok, text = self.call("probe", information_need=1, code='result = sql(\'SELECT nope FROM shop."orders"\')')
        self.assertFalse(ok)
        self.assertIn("not recorded as evidence", text)
        self.assertEqual(self.session.needs.needs[1].evidence, [])

    def test_python_probes_use_sql_and_set_result(self):
        self.set_needs()
        ok, text = self.call("probe", information_need=1,
                             code='df = sql(\'SELECT * FROM shop."orders"\')\nresult = int((df.status == "ok").sum())')
        self.assertTrue(ok, text)
        self.assertIn("180", text)
        ok, text = self.call("probe", information_need=1, code="x = 1")
        self.assertIn("did not set `result`", text)

    def test_a_probe_only_reads(self):
        self.set_needs()
        ok, text = self.call("probe", information_need=1, code="result = sql('CREATE TABLE scratch AS SELECT 1 AS x')")
        self.assertFalse(ok)
        self.assertIn("sql() only reads data", text)
        self.assertEqual(self.session.needs.needs[1].evidence, [])

    def test_a_long_reply_is_paged_and_read_without_running_again(self):
        self.set_needs()
        ok, text = self.call("probe", information_need=1, code="result = 'x' * 70000")
        self.assertTrue(ok, text)
        self.assertIn("[Output 1: characters 0 to 30,000 of", text)
        self.assertIn("read_result(output=1, offset=30000)", text)
        evidence = len(self.session.needs.needs[1].evidence)
        ok, text = self.call("read_result", output=1, offset=30000)
        self.assertTrue(ok, text)
        self.assertIn("read_result(output=1, offset=60000)", text)
        ok, text = self.call("read_result", output=1, offset=60000)
        self.assertIn("This is the end.]", text)
        self.assertEqual(len(self.session.needs.needs[1].evidence), evidence)  # reading is not probing
        self.assertFalse(self.call("read_result", output=2)[0])

    def test_an_information_need_can_be_probed_any_number_of_times(self):
        self.set_needs()
        for _ in range(4):
            self.assertTrue(self.call("probe", information_need=1, code='result = sql(\'SELECT count(*) FROM shop."orders"\')')[0])

    def test_every_need_is_probed_before_its_reading(self):
        self.set_needs()
        for number in ("1", "2"):
            ok, text = self.call("define_state", readings={number: "a reading"})
            self.assertFalse(ok)
            self.assertIn(f"Information need {number} has no evidence yet", text)
        self.assertTrue(self.call("probe", information_need=2,
                                  code='result = sql(\'SELECT sum(amount) AS total FROM shop."orders"\')')[0])
        self.assertTrue(self.call("define_state", readings={"2": "the sum of orders.amount"})[0])
        self.assertEqual(self.session.needs.unsettled(), [1])


class StateTests(ConductorToolsTestCase):
    def test_T_and_S_wait_for_every_information_need(self):
        self.set_needs()
        ok, text = self.define()
        self.assertFalse(ok)
        self.assertIn("Information needs still without a reading: 1, 2", text)
        self.assertEqual(self.session.T, {})  # refused as a whole
        self.settle_all(set_needs=False)
        ok, text = self.define()
        self.assertTrue(ok, text)
        self.assertIn("Next: call materialize", text)

    def test_T_needs_descriptions_and_a_source_list_per_column_and_S_must_be_python(self):
        self.settle_all()
        ok, text = self.call("define_state", T={"t": ["a"]}, column_descriptions={"t": {"a": "x"}},
                             column_sources={"t": {}})
        self.assertIn("Missing: t.a", text)
        ok, text = self.call("define_state", T={"t": ["a"]}, column_descriptions={"t": {"a": "x"}},
                             column_sources={"t": {"a": ["elsewhere.x.a"]}})
        self.assertIn("datasets this chat cannot use: elsewhere", text)
        ok, text = self.call("define_state", T={"shop.orders": ["id"]}, column_descriptions={},
                             column_sources={"shop.orders": {"id": ["shop.orders.id"]}})
        self.assertIn("new, simple names", text)
        ok, text = self.call("define_state", T={"shop": ["id"]}, column_descriptions={},
                             column_sources={"shop": {"id": ["shop.orders.id"]}})
        self.assertIn("new, simple names", text)
        ok, text = self.call("define_state", S='SELECT sum(amount) FROM orders_ok')
        self.assertIn("run SQL through sql", text)

    def test_view_descriptions_say_which_rows_a_view_of_T_holds(self):
        self.settle_all()
        sources = {"t": {"a": ["shop.orders.id"]}}
        ok, text = self.call("define_state", T={"t": ["a"]}, column_descriptions={"t": {"a": "x"}},
                             column_sources=sources, view_descriptions={"other": "rows"})
        self.assertIn("view_descriptions must map views of T", text)
        ok, text = self.call("define_state", T={"t": ["a"]}, column_descriptions={"t": {"a": "x"}},
                             column_sources=sources, view_descriptions={"t": "Orders with status ok."})
        self.assertTrue(ok, text)
        self.assertEqual(self.session.view_descriptions, {"t": "Orders with status ok."})


    def test_the_workflow_runs_in_order_and_the_answer_comes_after_s(self):
        self.settle_all()
        self.assertIn("Define T first", self.call("materialize")[1])
        self.define()
        self.assertIn("S has not run on the current T and S yet", self.call("answer", text="180000")[1])
        ok, text = self.call("materialize")  # fills T, then runs S
        self.assertTrue(ok, text)
        self.assertIn("orders_ok: 180 rows", text)
        self.assertIn("180000", text)  # 201000 minus the cancelled orders' 21000
        self.assertTrue(self.call("answer", text="180000")[0])
        self.assertEqual(self.session.answer, "180000")
        self.call("define_state", S="result = tables['orders_ok']['amount'].mean()")
        self.assertIsNone(self.session.answer)
        self.assertFalse(self.call("answer", text="180000")[0])  # S changed: run it again first
        ok, text = self.call("materialize")
        self.assertNotIn("orders_ok: 180 rows", text)  # T unchanged: only S runs
        self.assertIn("1000", text)

    def test_a_materializer_cannot_leave_a_source_changed(self):
        self.tools.materializer = careless_fill
        self.settle_all()
        self.define()
        self.assertTrue(self.call("materialize")[0])
        ok, text = self.call("probe", information_need=2, code='result = sql(\'SELECT count(*) AS n FROM shop."orders"\')')
        self.assertIn("200", text)  # the source is back as it was

    def test_a_list_of_records_from_s_is_shown_as_a_table_with_its_row_count(self):
        self.settle_all()
        self.define(S="result = [{'id': int(i), 'amount': int(a)} for i, a in zip(tables['orders_ok']['id'], tables['orders_ok']['amount'])][:3]")
        ok, text = self.call("materialize")
        self.assertTrue(ok, text)
        self.assertIn("Result of S:\n3 rows:\nid | amount\n1 | 10", text)

    def test_incomplete_materialization_is_reported(self):
        self.settle_all()
        self.call("define_state", T={"orders_ok": ["id", "amount", "region"]},
                  column_descriptions={"orders_ok": {}},
                  column_sources={"orders_ok": {"id": [], "amount": [], "region": ["shop.orders.region"]}},
                  S="result = 1")
        ok, text = self.call("materialize")
        self.assertFalse(ok)
        self.assertIn("orders_ok is missing the columns region", text)

    def test_every_call_is_logged_and_the_session_saved(self):
        self.set_needs()
        self.call("probe", information_need=1, code="result = sql('SELECT nope')")
        saved = json.loads((self.config.STATE_ROOT / "sessions" / "chat1.json").read_text())
        self.assertEqual([e["tool"] for e in saved["events"]], ["list_tables", "set_information_needs", "probe"])
        self.assertEqual([e["ok"] for e in saved["events"]], [True, True, False])
        self.assertEqual(saved["information_needs"]["1"]["text"], "Which orders are valid?")


if __name__ == "__main__":
    unittest.main()

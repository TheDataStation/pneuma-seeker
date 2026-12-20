import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import duckdb

from pneuma_seeker.config import Config
from pneuma_seeker.data.catalog import Catalog
from pneuma_seeker.discovery.descriptions import TableDescriptions
from pneuma_seeker.discovery.index import Discovery, build_candidates, cell, schema_key, table_text


class JudgeLLM:
    """A candidate table is relevant if its text mentions `marker`."""

    def __init__(self, marker: str = "sales", fail: bool = False):
        self.marker, self.fail = marker, fail
        self.calls = 0
        self._lock = threading.Lock()

    def chat(self, system, user, json_mode=False, effort=None):
        if self.fail:
            raise RuntimeError("model unavailable")
        if "Candidates:" not in user:  # a request for generated descriptions
            return json.dumps({"table_description": "A table.", "columns": {}})
        with self._lock:
            self.calls += 1
        parts = re.split(r"\n?\[(c\d+)\] ", user.split("Candidates:", 1)[1])[1:]
        return json.dumps({parts[i]: self.marker in parts[i + 1].lower() for i in range(0, len(parts), 2)})


def make_dataset(root: Path, name: str, tables: dict[str, str]) -> Path:
    """Writes each table (a CREATE TABLE statement) as <root>/<name>/<table>/<table>.parquet; returns the folder."""
    con = duckdb.connect()
    for table, sql in tables.items():
        con.execute(sql)
        out = root / name / table / f"{table}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY {table} TO '{out}' (FORMAT parquet)")
    con.close()
    return root / name


TABLES = {
    "sales_north": "CREATE TABLE sales_north AS SELECT * FROM (VALUES ('2020', 1.95), ('2021', 2.10)) t(year, jul)",
    "sales_south": "CREATE TABLE sales_south AS SELECT * FROM (VALUES ('2020', 3.10)) t(year, jul)",
    "store_status": "CREATE TABLE store_status AS SELECT * FROM (VALUES ('Downtown', 'closed')) t(store, status)",
    "staff_region": "CREATE TABLE staff_region AS SELECT * FROM (VALUES ('West', 192)) t(region, staff)",
}


class RepresentationTests(unittest.TestCase):
    def test_r1_text_takes_registered_descriptions_over_generated_ones(self):
        table = {
            "name": "t", "dataset_name": "d", "description": "",
            "columns": [{"name": "a", "description": "Registered a."}, {"name": "b"}, {"name": "c"}],
            "sample_rows": [["1", "2", "3"]],
        }
        generated = {"table": "Generated table.", "columns": {"a": "Generated a.", "b": "Generated b."}}
        self.assertEqual(table_text(table, 50, generated=generated).splitlines(), [
            "Table: t (dataset d)", "Description: Generated table.", "Columns:",
            "- a: Registered a.", "- b: Generated b.", "- c",
        ])
        self.assertNotIn("Sample rows", table_text(table, 50))
        self.assertEqual(len(cell("x" * 60)), 40)

    def test_identical_columns_form_one_family_with_any_members_generated_descriptions(self):
        cols = [{"name": "year", "type": "VARCHAR"}, {"name": "jul", "type": "DOUBLE"}]
        tables = [
            {"name": "sales_north", "dataset_name": "env", "columns": cols},
            {"name": "sales_south", "dataset_name": "env", "columns": cols},
            {"name": "store", "dataset_name": "env", "columns": [{"name": "b", "type": "VARCHAR"}]},
        ]
        candidates = build_candidates("env", tables, 50, 100, {"sales_south": {"table": "Monthly sales.", "columns": {}}})
        self.assertEqual([c["tables"] for c in candidates], [["sales_north", "sales_south"], ["store"]])
        self.assertTrue(candidates[0]["content"].startswith("Family of 2 tables with the same columns"))
        self.assertIn("Description: Monthly sales.", candidates[0]["content"])


class TableDescriptionsTests(unittest.TestCase):
    """Generated descriptions: kept per table, taken from the file first, generated for the rest."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.config = Config()
        self.config.STATE_ROOT = self.tmp / "state"
        self.file = self.tmp / "descriptions.jsonl"
        self.file.write_text(json.dumps({
            "dataset": "env", "table": "sales_other_member",
            "table_description": {"text": "Monthly sales.", "source": "llm"},
            "columns": [{"name": "year", "description": "Calendar year.", "source": "llm"}],
        }) + "\n")
        self.config.DESCRIPTIONS_FILE = str(self.file)
        self.prompts = []

        class StubLLM:
            def chat(inner, system, user, json_mode=False, effort=None):
                self.prompts.append(user)
                return json.dumps({"table_description": "Stores.", "columns": {"b": "A store."}})

        self.descriptions = TableDescriptions(self.config, StubLLM(), logging.getLogger("test"))
        self.tables = [
            {"name": "sales_first", "dataset_name": "env", "description": "", "sample_rows": [],
             "columns": [{"name": "year", "type": "VARCHAR", "description": ""}]},
            {"name": "store", "dataset_name": "env", "description": "", "sample_rows": [["x"]],
             "columns": [{"name": "b", "type": "VARCHAR", "description": ""}]},
            {"name": "done", "dataset_name": "env", "description": "Curated.", "sample_rows": [],
             "columns": [{"name": "c", "type": "VARCHAR", "description": "Curated c."}]},
        ]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fill(self):
        return self.descriptions.fill("env", self.tables, schema_key, cell, members={"sales_first": ["sales_other_member"]})

    def test_file_first_then_generated_and_nothing_for_fully_described_tables(self):
        out = self.fill()
        self.assertEqual(out["sales_first"]["table"], "Monthly sales.")  # from the file, under another member's name
        self.assertEqual(out["store"]["columns"], {"b": "A store."})
        self.assertNotIn("done", out)
        self.assertEqual(len(self.prompts), 1)
        self.assertIn('"table_description"', self.prompts[0])  # the JSON shape is asked for

    def test_a_table_whose_descriptions_cannot_be_generated_is_not_stored(self):
        def broken(system, user, json_mode=False, effort=None):
            raise RuntimeError("no model")
        self.descriptions.llm.chat = broken
        out = self.fill()
        self.assertNotIn("store", out)
        self.assertNotIn("store", self.descriptions.stored("env"))

    def test_stored_descriptions_are_reused_until_the_columns_change(self):
        self.fill()
        self.fill()
        self.assertEqual(len(self.prompts), 1)
        self.tables[1]["columns"].append({"name": "c2", "type": "INTEGER", "description": ""})
        self.fill()
        self.assertEqual(len(self.prompts), 2)


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.config = Config()
        self.config.STATE_ROOT = self.tmp / "state"
        self.config.DESCRIPTIONS_FILE = ""
        self.catalog = Catalog(self.config)
        folder = make_dataset(self.tmp / "data", "env", TABLES)
        self.catalog.register("env", "parquet_dir", {"path": str(folder)})
        self.catalog.set_descriptions("env", {"tables": {"store_status": "Whether each store is open."},
                                              "columns": {"store_status": {"status": "open or closed"}}})
        self.llm = JudgeLLM()
        self.discovery = Discovery(self.config, self.catalog, self.llm)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_returns_the_relevant_tables_with_their_registered_descriptions(self):
        found = self.discovery.discover("July sales in the north", "env", k=2)
        self.assertEqual(sorted(t["table"] for t in found["tables"]), ["sales_north", "sales_south"])
        self.assertFalse(found["fallback"])
        store = self.discovery.describe("env", ["store_status"])[0]
        self.assertEqual(store["description"], "Whether each store is open.")
        self.assertEqual({c["name"]: c["description"] for c in store["columns"]}, {"store": "", "status": "open or closed"})

    def test_index_is_reused_and_rebuilt_when_the_descriptions_change(self):
        self.assertEqual(self.discovery.status("env"), "missing")
        self.discovery.discover("sales", "env")
        self.assertEqual(self.discovery.status("env"), "current")
        self.catalog.set_descriptions("env", {"tables": {"staff_region": "Air quality days."}})
        self.assertEqual(self.discovery.status("env"), "stale")
        self.discovery.discover("sales", "env")
        self.assertEqual(self.discovery.status("env"), "current")

    def test_falls_back_to_the_bm25_top_k_when_the_classifier_fails(self):
        self.discovery.discover("sales", "env")  # builds the index (descriptions generated) while the model works
        self.llm.fail = True
        found = self.discovery.discover("sales north", "env", k=1)
        self.assertTrue(found["fallback"])
        self.assertEqual(len(found["tables"]), 2)  # the top candidate is the sales family: both its tables


if __name__ == "__main__":
    unittest.main()

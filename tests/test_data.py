import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import duckdb

from pneuma_seeker.config import Config
from pneuma_seeker.data import benchmarks
from pneuma_seeker.data.catalog import Catalog
from pneuma_seeker.data.connectors import build
from pneuma_seeker.data.workspace import Workspaces
from pneuma_seeker.pitfalls.data_pitfalls import DataPitfalls


class TempStateTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.config = Config()
        self.config.STATE_ROOT = self.tmp / "state"
        self.catalog = Catalog(self.config)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def csv_dataset(self, name: str, files: dict[str, str]) -> Path:
        folder = self.tmp / "data" / name
        folder.mkdir(parents=True, exist_ok=True)
        for file, text in files.items():
            (folder / file).write_text(text)
        return folder


class CatalogTests(TempStateTestCase):
    def test_register_reports_changes_and_checks_names(self):
        folder = self.csv_dataset("sales", {"orders.csv": "id,amount\n1,10\n"})
        self.assertTrue(self.catalog.register("sales", "csv_dir", {"path": str(folder)}))
        self.assertFalse(self.catalog.register("sales", "csv_dir", {"path": str(folder)}))  # unchanged
        self.assertEqual(self.catalog.names(), ["sales"])
        self.assertEqual(self.catalog.table_names("sales"), ["orders"])
        for bad in (("Sales", "csv_dir"), ("sales2", "nope")):
            with self.assertRaises(ValueError):
                self.catalog.register(bad[0], bad[1], {"path": str(folder)})

    def test_descriptions_are_kept_and_dropped_with_the_dataset(self):
        folder = self.csv_dataset("sales", {"orders.csv": "id\n1\n"})
        self.catalog.register("sales", "csv_dir", {"path": str(folder)})
        self.assertEqual(self.catalog.descriptions("sales"), {"dataset": "", "tables": {}, "columns": {}})
        self.catalog.set_descriptions("sales", {"tables": {"orders": "One row per order."}})
        self.assertEqual(self.catalog.descriptions("sales")["tables"], {"orders": "One row per order."})
        self.catalog.remove("sales")
        self.assertEqual(self.catalog.names(), [])
        self.assertEqual(self.catalog.descriptions("sales")["tables"], {})


class WorkspaceTests(TempStateTestCase):
    def setUp(self):
        super().setUp()
        folder = self.csv_dataset("sales", {"orders.csv": "id,amount\n1,10\n2,20\n"})
        self.catalog.register("sales", "csv_dir", {"path": str(folder)})
        self.workspaces = Workspaces(self.config, self.catalog)
        self.workspace = self.workspaces.get("chat1")

    def tearDown(self):
        self.workspaces.close_all()
        super().tearDown()

    def test_datasets_are_queried_by_name_and_chat_tables_persist(self):
        self.workspace.attach("sales")
        self.assertEqual(self.workspace.execute('SELECT sum(amount) AS s FROM sales."orders"').iloc[0, 0], 30)
        self.workspace.execute("CREATE TABLE t AS SELECT 1 AS x")
        self.workspaces.close("chat1")
        again = self.workspaces.get("chat1")
        self.assertEqual(again.execute("SELECT x FROM t").iloc[0, 0], 1)
        again.drop("t")
        with self.assertRaises(duckdb.Error):
            again.execute("SELECT x FROM t")

    def test_reopen_keeps_the_chat_tables_and_attaches_the_datasets_again(self):
        self.workspace.attach("sales")
        self.workspace.execute("CREATE TABLE built AS SELECT 7 AS x")
        self.assertEqual(self.workspace.reopen(), ["sales"])
        self.assertEqual(self.workspace.execute("SELECT x FROM built").iloc[0, 0], 7)
        self.assertEqual(self.workspace.execute('SELECT count(*) FROM sales."orders"').iloc[0, 0], 2)

    def test_held_runs_of_statements_do_not_interleave(self):
        order = []

        def run(name):
            with self.workspace.held():
                order.append(f"{name} start")
                time.sleep(0.05)
                self.workspace.execute("SELECT 1")
                order.append(f"{name} end")

        threads = [threading.Thread(target=run, args=(n,)) for n in ("a", "b", "c")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertTrue(all(order[i].endswith("start") and order[i + 1].endswith("end")
                            and order[i].split()[0] == order[i + 1].split()[0] for i in range(0, 6, 2)))

    def test_a_dataframe_with_text_is_saved_and_read_back(self):
        import pandas as pd
        self.workspace.save_frame("names", pd.DataFrame({"name": ["Ana", "Bo"], "n": [1, 2]}))
        self.assertEqual(self.workspace.execute("SELECT name FROM names ORDER BY n")["name"].tolist(), ["Ana", "Bo"])

    def test_closing_with_delete_removes_the_file(self):
        self.workspace.execute("SELECT 1")
        self.workspaces.close("chat1", delete=True)
        self.assertFalse((self.config.workspace_root / "chat1.duckdb").exists())


class DataPitfallsBuildTests(TempStateTestCase):
    def test_pitfalls_are_built_once_and_stale_when_the_data_changes(self):
        rows = "\n".join(["status,material"] + [f"{'excluded' if i % 10 == 0 else 'ok'},{['A', 'a', 'B'][i % 3]}"
                                                 for i in range(200)])
        folder = self.csv_dataset("finds", {"finds.csv": rows + "\n"})
        self.catalog.register("finds", "csv_dir", {"path": str(folder)})
        pitfalls = DataPitfalls(self.config, self.catalog)
        self.assertEqual(pitfalls.status("finds"), "missing")
        self.assertTrue(pitfalls.build("finds"))
        self.assertFalse(pitfalls.build("finds"))  # current
        kinds = {(p["column"], p["kind"]) for p in pitfalls.load("finds")["finds"]}
        self.assertIn(("material", "spelling_variants"), kinds)
        (folder / "more.csv").write_text("x\n1\n")
        self.assertEqual(pitfalls.status("finds"), "stale")


class BenchmarkSetupTests(TempStateTestCase):
    def test_metadata_rows_become_descriptions_under_cleaned_names(self):
        folder = self.csv_dataset("books", {"Book Info.csv": "Book ID,Avg Rating\n1,4.5\n"})
        names = benchmarks.table_names(build("csv_dir", {"path": str(folder)}))
        rows = [
            {"table_name": "", "column_name": "", "description": "Books and ratings."},
            {"table_name": "Book Info.csv", "column_name": "", "description": "One row per book."},
            {"table_name": "book info", "column_name": "Avg Rating", "description": "Mean rating, 1 to 5."},
            {"table_name": "Book Info", "column_name": "Missing", "description": "x"},
            {"table_name": "Nope", "column_name": "", "description": "y"},
            {"table_name": "Book Info", "column_name": "Book ID", "description": "  "},
        ]
        described, unmatched = benchmarks.descriptions_from(rows, names)
        self.assertEqual(described, {"dataset": "Books and ratings.", "tables": {"book_info": "One row per book."},
                                     "columns": {"book_info": {"avg_rating": "Mean rating, 1 to 5."}}})
        self.assertEqual(unmatched, ["column Book Info.Missing", "table Nope"])

    def test_setup_registers_describes_and_unregisters_stale_datasets(self):
        root = self.tmp / "bench"
        (root / "archeology" / "dataset").mkdir(parents=True)
        (root / "archeology" / "dataset" / "sites.csv").write_text("Site,Year\nA,1990\n")
        (root / "archeology" / "metadata.csv").write_text("table_name,description\nsites.csv,Excavation sites.\n")
        (root / "archeology" / "archeology_tabular.json").write_text("[]")
        old = self.csv_dataset("old", {"x.csv": "a\n1\n"})
        self.catalog.register("old", "csv_dir", {"path": str(old)})
        with patch.object(benchmarks.BenchmarkSetup, "build_indices"), \
                patch.object(benchmarks, "sources", lambda r, h: {"archeology": {
                    "benchmark": "archeology", "database": "archeology", "type": "csv_dir",
                    "config": {"path": str(r / "archeology" / "dataset"), "file_pattern": "*.csv"}}}):
            benchmarks.BenchmarkSetup(self.config, root, "localhost").run()
        self.assertEqual(self.catalog.names(), ["archeology"])
        self.assertEqual(self.catalog.descriptions("archeology")["tables"], {"sites": "Excavation sites."})


if __name__ == "__main__":
    unittest.main()

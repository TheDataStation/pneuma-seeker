import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import duckdb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from pneuma_seeker.data.connectors import DatasetUnavailable, build


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name: str, text: str) -> Path:
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path


def attached(connector, alias: str = "ds") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    connector.attach(con, alias)
    return con


class FileConnectorTests(TempDirTestCase):
    def test_parquet_dir_exposes_one_cleaned_view_per_table_folder(self):
        (self.tmp / "pq" / "My Table").mkdir(parents=True)
        (self.tmp / "pq" / "empty").mkdir()
        for i in (1, 2):  # a table may be split across files
            duckdb.sql(f"COPY (SELECT {i} AS \"Some Col\") TO '{self.tmp}/pq/My Table/part{i}.parquet' (FORMAT parquet)")
        connector = build("parquet_dir", {"path": str(self.tmp / "pq")})
        self.assertEqual(connector.table_names(), ["my_table"])
        con = attached(connector)
        self.assertEqual(sorted(con.execute('SELECT some_col FROM ds."my_table"').fetchall()), [(1,), (2,)])

    def test_csv_dir_reads_csv_and_tsv_files(self):
        self.write("csv/Sales 2024.csv", "Amount ($),Region\n10,east\n")
        self.write("csv/t.tsv", "a\tb\n1\t2\n")
        connector = build("csv_dir", {"path": str(self.tmp / "csv"), "file_pattern": "*.*sv"})
        con = attached(connector)
        self.assertEqual(connector.table_names(), ["sales_2024", "t"])
        self.assertEqual(con.execute('SELECT amount_usd, region FROM ds."sales_2024"').fetchall(), [(10, "east")])
        self.assertEqual(con.execute('SELECT b FROM ds."t"').fetchall(), [(2,)])

    def test_csv_layouts_are_stored_once_and_read_files_the_same_way(self):
        self.write("csv/Sales 2024.csv", 'Amount ($),Region,Note\n10,east,"two\nlines"\n20,west,x\n')
        self.write("csv/t.tsv", "a\tb\n1\t2\n")
        config = {"path": str(self.tmp / "csv"), "file_pattern": "*.*sv"}
        queries = ['SELECT * FROM ds."sales_2024" ORDER BY 1', 'SELECT * FROM ds."t"']
        with unittest.mock.patch.dict(os.environ, {"SEEKER_STATE_ROOT": str(self.tmp / "state")}):
            detected = [attached(build("csv_dir", config)).execute(q).fetchall() for q in queries]
            connector = build("csv_dir", config)
            self.assertEqual(connector.build_layouts(), 2)
            self.assertEqual(connector.build_layouts(), 0)  # current

            fresh = build("csv_dir", config)
            relations = fresh.relations(duckdb.connect(), "ds")
            self.assertTrue(all("auto_detect=false" in r for r in relations.values()))
            con = attached(fresh)
            self.assertEqual([con.execute(q).fetchall() for q in queries], detected)
            self.assertEqual(detected[0][0], (10, "east", "two\nlines"))

            # A changed file is detected again until its layout is rebuilt.
            self.write("csv/t.tsv", "a\tb\tc\n1\t2\t3\n")
            relations = build("csv_dir", config).relations(duckdb.connect(), "ds")
            self.assertNotIn("auto_detect=false", relations["t"])
            self.assertEqual(attached(build("csv_dir", config)).execute('SELECT c FROM ds."t"').fetchall(), [(3,)])

    def test_csv_rows_with_quoted_fields_are_all_read(self):
        rows = ["city,lat,pop"] + [f'"Town {i}, ""the old""",{i}.5,{i}' for i in range(50)] + ['Plain,1.5,7']
        self.write("q/cities.csv", "\n".join(rows) + "\n")
        con = attached(build("csv_dir", {"path": str(self.tmp / "q")}))
        self.assertEqual(con.execute('SELECT count(*) FROM ds."cities"').fetchone()[0], 51)

    def test_duckdb_and_sqlite_files_are_attached_read_only(self):
        db = duckdb.connect(str(self.tmp / "x.duckdb"))
        db.execute('CREATE TABLE "Big Table" AS SELECT 1 AS "A B"')
        db.close()
        sq = sqlite3.connect(self.tmp / "x.sqlite")
        sq.execute('CREATE TABLE Foo ("Bar Baz" INT)')
        sq.execute("INSERT INTO Foo VALUES (5)")
        sq.commit()
        sq.close()
        for kind, file, table, column, value in (
            ("duckdb", "x.duckdb", "big_table", "a_b", 1),
            ("sqlite", "x.sqlite", "foo", "bar_baz", 5),
        ):
            con = attached(build(kind, {"path": str(self.tmp / file)}))
            self.assertEqual(con.execute(f'SELECT {column} FROM ds."{table}"').fetchall(), [(value,)])
            with self.assertRaises(duckdb.Error):
                con.execute("CREATE TABLE ds__source.main.nope AS SELECT 1")

    def test_missing_sources_are_unavailable(self):
        for kind, config in (
            ("parquet_dir", {"path": str(self.tmp / "nope")}),
            ("csv_dir", {"path": str(self.tmp / "nope")}),
            ("duckdb", {"path": str(self.tmp / "nope.duckdb")}),
        ):
            connector = build(kind, config)
            with self.assertRaises(DatasetUnavailable):
                attached(connector)
            ok, error, count = connector.health_check()
            self.assertFalse(ok)
            self.assertIn("not found", error)

    def test_fingerprint_changes_with_the_files(self):
        self.write("csv/a.csv", "x\n1\n")
        connector = build("csv_dir", {"path": str(self.tmp / "csv")})
        before = connector.fingerprint()
        self.write("csv/b.csv", "x\n2\n")
        self.assertNotEqual(connector.fingerprint(), before)

    def test_file_patterns_cannot_leave_the_folder(self):
        for pattern in ("../*.csv", "/etc/*"):
            with self.assertRaises(ValueError):
                build("csv_dir", {"path": str(self.tmp), "file_pattern": pattern})

    def test_lockdown_limits_reads_to_the_source(self):
        self.write("csv/a.csv", "x\n1\n")
        outside = self.write("secret.csv", "s\n1\n")
        connector = build("csv_dir", {"path": str(self.tmp / "csv")})
        con = attached(connector)
        connector.lockdown(con)
        self.assertEqual(con.execute('SELECT x FROM ds."a"').fetchall(), [(1,)])
        with self.assertRaises(duckdb.Error):
            con.execute(f"SELECT * FROM read_csv('{outside}')")


class PostgresConnectorTests(unittest.TestCase):
    config = {"host": "db.example", "port": 5433, "dbname": "sales", "user": "a@b", "password": "p@ss/word"}

    def test_uri_is_percent_encoded_and_secrets_are_masked(self):
        connector = build("postgres", {**self.config, "schema": "crm"})
        self.assertEqual(connector.connection_uri(), "postgresql://a%40b:p%40ss%2Fword@db.example:5433/sales")
        self.assertEqual(connector.redacted_config()["password"], "••••••••")
        self.assertEqual(connector.redacted_config()["schema"], "crm")
        self.assertNotIn("p@ss/word", connector.scrub(f"failed: {connector.connection_uri()} p@ss/word"))

    def test_unreachable_server_is_reported_without_the_password(self):
        connector = build("postgres", {**self.config, "host": "127.0.0.1", "port": 1})
        ok, error, _ = connector.health_check()
        self.assertFalse(ok)
        self.assertNotIn("p@ss/word", error)

    @unittest.skipUnless(os.getenv("PNEUMA_TEST_POSTGRES_DSN"), "set PNEUMA_TEST_POSTGRES_DSN to test a live Postgres")
    def test_live_database_tables_are_views(self):
        from urllib.parse import urlparse

        dsn = urlparse(os.environ["PNEUMA_TEST_POSTGRES_DSN"])
        connector = build("postgres", {
            "host": dsn.hostname, "port": dsn.port or 5432, "dbname": dsn.path.lstrip("/"),
            "user": dsn.username, "password": dsn.password or "",
        })
        ok, error, _ = connector.health_check()
        self.assertTrue(ok, error)


if __name__ == "__main__":
    unittest.main()

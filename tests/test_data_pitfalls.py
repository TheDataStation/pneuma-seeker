import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import duckdb

from pneuma_seeker.pitfalls.data_pitfalls import NOTE, filtered_literals, fires, note_text, notes, scan_table


class ScanTests(unittest.TestCase):
    """Finds pitfalls in a small table, as Agentic Catalog's rules do."""

    def setUp(self):
        self.con = duckdb.connect()
        rows = []
        for i in range(200):
            rows.append((
                f"case{i}",
                "excluded" if i % 10 == 0 else "ok",  # a status column: 10% on the other value
                ["A", "a", "B"][i % 3],  # spelling variants
                ["ab cd: 1", "ab cd: 2", "ef"][i % 3],  # a shared prefix
                "x" if i == 7 else f"{i},000",  # counts as text, one that does not parse
            ))
        self.con.execute("CREATE TABLE t (id VARCHAR, status VARCHAR, material VARCHAR, source VARCHAR, n VARCHAR)")
        self.con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?)", rows)
        self.run = lambda sql: self.con.execute(sql).df()

    def test_each_kind_is_found_with_its_evidence(self):
        found = {(p["column"], p["kind"]): p for p in scan_table(self.run, "t", "t")}
        self.assertIn(("status", "status_column"), found)
        self.assertIn(("material", "spelling_variants"), found)
        self.assertEqual(found[("material", "spelling_variants")]["evidence"]["examples"], [["A", "a"]])
        self.assertIn(("source", "shared_prefix"), found)
        self.assertEqual(found[("n", "not_a_number")]["evidence"]["examples"], ["x"])
        self.assertNotIn("_pitfall_sample", set(self.con.execute("SHOW TABLES").df()["name"]))


class NoteTests(unittest.TestCase):
    STATUS = {"column": "status", "kind": "status_column",
              "evidence": {"values": [{"value": "ok", "count": 180}, {"value": "excluded", "count": 20}]}}
    VARIANTS = {"column": "material", "kind": "spelling_variants", "evidence": {"examples": [["A", "a"]]}}

    def test_a_note_fires_when_code_touches_a_pitfall_without_handling_it(self):
        self.assertTrue(fires(self.STATUS, "SELECT count(*) FROM t"))  # the flag is never used
        self.assertFalse(fires(self.STATUS, "SELECT count(*) FROM t WHERE status = 'ok'"))
        self.assertTrue(fires(self.VARIANTS, "SELECT material, count(*) FROM t GROUP BY material"))
        self.assertFalse(fires(self.VARIANTS, "SELECT lower(material), count(*) FROM t GROUP BY 1"))
        spaced = {"column": "title", "kind": "spelling_variants",
                  "evidence": {"examples": [["Ab c", "Abc"]]}}
        self.assertTrue(fires(spaced, "SELECT * FROM t WHERE title ILIKE '%ab c%'"))  # pattern matching compares too
        self.assertFalse(fires(spaced, "SELECT * FROM t WHERE regexp_replace(lower(title), '[^a-z]', '', 'g') IN ('abc')"))

    def test_notes_are_limited_once_per_chat_and_of_the_chosen_kinds(self):
        code = "SELECT material, count(*) FROM t GROUP BY material"
        pitfalls = {"t": [self.STATUS, self.VARIANTS]}
        warned: set = set()
        first = notes(code, [("ds", "t")], lambda ds: pitfalls, {"status_column", "spelling_variants"}, warned, 1)
        self.assertEqual(first, [f"t: {note_text(self.STATUS)}"])  # status columns come first
        second = notes(code, [("ds", "t")], lambda ds: pitfalls, {"status_column", "spelling_variants"}, warned, 3)
        self.assertEqual(len(second), 1)  # the other pitfall, once
        self.assertEqual(notes(code, [("ds", "t")], lambda ds: pitfalls, {"status_column"}, set(), 3),
                         [f"t: {note_text(self.STATUS)}"])
        self.assertIn("without looking at the question", NOTE)


class FilteredLiteralTests(unittest.TestCase):
    def test_the_literals_a_column_is_filtered_by(self):
        code = ('''SELECT * FROM t WHERE LOWER(title) LIKE '%ab c%' AND t."artist" = 'Beyonc''e' '''
                "AND store IN ('Apple Music', 'iTunes') AND country != 'UK' AND title ILIKE 'x%'")
        self.assertEqual(filtered_literals(code, "title"), [("like", "%ab c%", True), ("ilike", "x%", True)])
        self.assertEqual(filtered_literals(code, "artist"), [("=", "Beyonc'e", False)])
        self.assertEqual(filtered_literals(code, "store"), [("=", "Apple Music", False), ("=", "iTunes", False)])
        self.assertEqual(filtered_literals(code, "country"), [])  # a negated comparison is left out


if __name__ == "__main__":
    unittest.main()

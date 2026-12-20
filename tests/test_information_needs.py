import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from pneuma_seeker.session.information_needs import InformationNeeds


class InformationNeedsTests(unittest.TestCase):
    def setUp(self):
        self.needs = InformationNeeds(["Which values of status mark a closed case?", "Does 'recent' mean the last year?",
                                       "How are amounts recorded?"])

    def test_needs_are_numbered_from_one(self):
        self.assertEqual(sorted(self.needs.needs), [1, 2, 3])
        self.assertEqual(self.needs.needs[2].text, "Does 'recent' mean the last year?")

    def test_a_need_is_settled_by_tagged_evidence_and_then_a_reading(self):
        self.assertEqual(self.needs.unsettled(), [1, 2, 3])
        recorded = self.needs.record([
            {"answer": "closed, open", "need": 1},
            {"answer": "2019-2024", "need": [3, 2]},
            {"answer": "x"},  # untagged
        ])
        self.assertEqual(recorded, [1, 3, 2])
        self.assertEqual(self.needs.unsettled(), [1, 2, 3])  # evidence alone does not settle a need
        self.assertIsNone(self.needs.set_readings({"1": "closed", "2": "the last 12 months", "3": "in cents"}))
        self.assertEqual(self.needs.unsettled(), [])

    def test_a_need_takes_a_reading_only_once_it_has_evidence(self):
        self.assertIn("has no evidence yet", self.needs.set_readings({"1": "a reading"}))
        self.needs.record([{"answer": "closed, done, ok", "need": 1}])
        self.assertIsNone(self.needs.set_readings({"1": "closed and done mark a closed case"}))
        self.assertIn("   reading: closed and done mark a closed case", self.needs.render())

    def test_a_failed_probe_is_not_evidence(self):
        self.assertEqual(self.needs.record([{"answer": "Could not resolve", "need": 1, "failed": True}]), [])
        self.assertEqual(self.needs.needs[1].evidence, [])

    def test_render_asks_for_a_reading_after_repeated_probes(self):
        self.needs.record([{"answer": "unclear", "need": 1}])
        self.assertNotIn("PROBED", self.needs.render())
        self.needs.record([{"answer": "still unclear", "need": 1}])
        self.assertIn("probed 2 times, the most allowed: state its reading", self.needs.render())

    def test_revision_rewords_adds_and_drops_with_stable_numbers(self):
        self.needs.record([{"answer": "a", "need": 1}])
        self.assertIsNone(self.needs.revise({"1": "Which status values mark a resolved case?", "3": None,
                                             "4": "Is a reopened case closed?"}))
        self.assertEqual(sorted(self.needs.needs), [1, 2, 4])
        self.assertEqual(self.needs.needs[1].evidence, ["a"])  # a reworded need keeps its evidence
        self.assertIn("must be a number", self.needs.revise({"x": "?"}))

    def test_render_shows_what_settled_each_and_what_the_open_ones_lack(self):
        self.needs.record([{"answer": "closed, open", "need": 1}])
        text = self.needs.render()
        self.assertIn("1. Which values of status mark a closed case?\n   evidence: closed, open\n   no reading yet: state its reading", text)
        self.assertIn("2. Does 'recent' mean the last year?\n   no reading yet: probe it (probe with information_need 2)", text)


if __name__ == "__main__":
    unittest.main()

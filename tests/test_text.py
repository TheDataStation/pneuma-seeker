import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import pandas as pd

from pneuma_seeker.agents.skills import skill
from pneuma_seeker.text import dataframe_to_text


class TextTests(unittest.TestCase):
    def test_results_keep_every_digit_that_matters_and_long_text_whole(self):
        text = dataframe_to_text(pd.DataFrame({"ca_ppm": [207878.8774], "small": [7.95e-13]}))
        self.assertIn("207878.8774", text)
        self.assertIn("7.95e-13", text)
        long_text = "word " * 2000  # 10,000 characters in one cell
        self.assertIn(" ".join(long_text.split()), dataframe_to_text(pd.DataFrame({"body": [long_text]})))

    def test_skills_load_without_front_matter(self):
        for role in ("conductor", "materializer"):
            text = skill(role)
            self.assertFalse(text.startswith("---"))
            self.assertIn("# Pneuma-Seeker", text)


if __name__ == "__main__":
    unittest.main()

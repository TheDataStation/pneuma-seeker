import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from pneuma_seeker.config import Config


class ConfigTests(unittest.TestCase):
    def config(self, env: dict, dotenv: str = "") -> Config:
        folder = tempfile.mkdtemp()
        Path(folder, ".env").write_text(dotenv)
        cwd = os.getcwd()
        os.chdir(folder)
        try:
            with mock.patch.dict(os.environ, env, clear=True):
                return Config()
        finally:
            os.chdir(cwd)

    def test_one_model_with_the_providers_own_key_and_endpoint(self):
        found = self.config({"MODEL": "gpt-6-luna", "OPENAI_API_KEY": "k1"})
        self.assertEqual((found.MODEL, found.PROVIDER, found.HARNESS, found.EFFORT), ("gpt-6-luna", "openai", "goose", "medium"))
        self.assertEqual((found.API_KEY, found.BASE_URL), ("k1", None))
        found = self.config({"MODEL": "claude-sonnet-5-5", "PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k2"})
        self.assertEqual((found.API_KEY, found.BASE_URL), ("k2", "https://api.anthropic.com/v1/"))

    def test_a_dotenv_file_is_read_and_the_environment_wins(self):
        found = self.config({"EFFORT": "high"}, "MODEL=gpt-6-luna\nEFFORT=low\n# a comment\nOPENAI_API_KEY='k3'\n")
        self.assertEqual((found.MODEL, found.EFFORT, found.API_KEY), ("gpt-6-luna", "high", "k3"))


if __name__ == "__main__":
    unittest.main()

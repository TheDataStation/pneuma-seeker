import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from pneuma_seeker.agents.base import make_agent
from pneuma_seeker.agents.claude_code import ClaudeCodeAgent
from pneuma_seeker.agents.goose import GooseAgent, parse_stream, profile
from pneuma_seeker.config import Config

STREAM = "\n".join(json.dumps(e) for e in [
    {"type": "message", "message": {"id": "r1", "role": "assistant", "content": [
        {"type": "toolRequest", "id": "c1", "toolCall": {"status": "success", "value": {"name": "seeker__probe"}}}]}},
    {"type": "message", "message": {"id": None, "role": "user", "content": [{"type": "toolResponse", "id": "c1"}]}},
    {"type": "message", "message": {"id": "r2", "role": "assistant", "content": [{"type": "text", "text": "The total"}]}},
    {"type": "message", "message": {"id": "r2", "role": "assistant", "content": [{"type": "text", "text": " is 42."}]}},
    {"type": "complete", "total_tokens": 1100, "input_tokens": 1000, "output_tokens": 100,
     "cache_read_input_tokens": 600, "cache_write_input_tokens": 300, "cost_usd": 0.01},
]) + "\n"


class GooseAgentTests(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.config.HARNESS, self.config.MODEL = "goose", "gpt-6-luna"

    def test_the_harness_is_chosen_by_agent_harness(self):
        self.assertIsInstance(make_agent(self.config), GooseAgent)
        self.config.HARNESS = "claude_code"
        self.assertIsInstance(make_agent(self.config), ClaudeCodeAgent)
        self.config.HARNESS = "other"
        with self.assertRaises(ValueError):
            make_agent(self.config)

    def test_the_profile_enables_only_the_seeker_endpoint_with_the_chat_token(self):
        found = profile(self.config, "http://127.0.0.1:8770/conductor/", "tok")
        enabled = [name for name, e in found["extensions"].items() if e["enabled"]]
        self.assertEqual(enabled, ["seeker"])
        seeker = found["extensions"]["seeker"]
        self.assertEqual((seeker["type"], seeker["uri"], seeker["headers"]),
                         ("streamable_http", "http://127.0.0.1:8770/conductor/", {"Authorization": "Bearer tok"}))
        self.assertEqual(found["providers"], {"openai": {"enabled": True, "model": "gpt-6-luna", "configured": True}})
        self.assertFalse(found["extensions"]["developer"]["enabled"])  # no shell or file tools

    def test_the_stream_gives_the_last_message_turns_and_tokens(self):
        run = parse_stream(STREAM)
        self.assertTrue(run.ok)
        self.assertEqual(run.final_text, "The total is 42.")
        self.assertEqual(run.turns, 2)
        self.assertEqual(run.tokens, {"input": 1000, "cached_input": 600, "cache_write": 300, "output": 100})
        self.assertEqual(len(run.stream.splitlines()), 3)  # the messages, rebuilt from their chunks
        self.assertFalse(parse_stream("not json\n").ok)

    def test_a_run_uses_a_fresh_absolute_profile_and_the_skill_as_system_prompt(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            seen = tmp / "seen.json"
            fake = tmp / "goose"
            fake.write_text("#!/bin/sh\n"
                            f"cat \"$XDG_CONFIG_HOME/goose/config.yaml\" > {seen}\n"
                            f"printf '%s' \"$*\" > {tmp / 'args.txt'}\n"
                            f"cat {tmp / 'stream.jsonl'}\n")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            (tmp / "stream.jsonl").write_text(STREAM)
            old_path = os.environ["PATH"]
            os.environ["PATH"] = f"{tmp}{os.pathsep}{old_path}"
            try:
                run = GooseAgent(self.config).run("What is the total?", "http://seeker/conductor/", "tok", system="SKILL")
            finally:
                os.environ["PATH"] = old_path
            self.assertTrue(run.ok, run.error)
            self.assertEqual(run.final_text, "The total is 42.")
            self.assertEqual(json.loads(seen.read_text())["extensions"]["seeker"]["headers"]["Authorization"], "Bearer tok")
            args = (tmp / "args.txt").read_text()
            self.assertIn("--no-session", args)
            self.assertIn("--system SKILL", args)
            self.assertIn("--model gpt-6-luna", args)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

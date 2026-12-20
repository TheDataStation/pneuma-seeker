import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from pneuma_seeker.agents.base import SERVER, AgentRun
from pneuma_seeker.config import Config

__all__ = ["AgentRun", "ClaudeCodeAgent", "parse_stream"]


def oauth_token(config: Config) -> str:
    """Returns the token Claude Code signs in with (environment, else CLAUDE_TOKEN_FILE). Raises RuntimeError."""
    token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "")
    if not token and config.CLAUDE_TOKEN_FILE and Path(config.CLAUDE_TOKEN_FILE).exists():
        for line in Path(config.CLAUDE_TOKEN_FILE).read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "CLAUDE_CODE_OAUTH_TOKEN":
                token = value.strip().strip('"')
    if not token:
        raise RuntimeError("No CLAUDE_CODE_OAUTH_TOKEN: set it, or CLAUDE_TOKEN_FILE to a file holding it.")
    return token


def parse_stream(stdout: str) -> AgentRun:
    """Returns the run's last message, turns, tokens and cost from Claude Code's stream-json output."""
    events = []
    for line in stdout.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    result = next((e for e in reversed(events) if e.get("type") == "result"), None) or {}
    usage = result.get("modelUsage") or {}
    plain = sum(u.get("inputTokens", 0) for u in usage.values())
    read = sum(u.get("cacheReadInputTokens", 0) for u in usage.values())
    write = sum(u.get("cacheCreationInputTokens", 0) for u in usage.values())
    texts: list[str] = []
    for e in events:
        if e.get("type") == "assistant":
            parts = [c["text"] for c in e.get("message", {}).get("content", []) if c.get("type") == "text"]
            if parts:
                texts = parts
    final = result.get("result") if isinstance(result.get("result"), str) and result.get("result") else "\n".join(texts)
    return AgentRun(
        ok=bool(result) and result.get("subtype") == "success" and not result.get("is_error"),
        final_text=final or "",
        turns=result.get("num_turns"),
        tokens={"input": plain + read + write, "cached_input": read, "cache_write": write,
                "output": sum(u.get("outputTokens", 0) for u in usage.values())},
        cost_usd=result.get("total_cost_usd"),
        error="" if result else "no result event",
        stream=stdout,
    )


class ClaudeCodeAgent:
    """Starts one headless Claude Code run per task, connected to one Pneuma-Seeker MCP endpoint."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def command(self, prompt: str, mcp_url: str, token: str, system: str = "") -> list[str]:
        mcp = {"mcpServers": {SERVER: {"type": "http", "url": mcp_url, "headers": {"Authorization": f"Bearer {token}"}}}}
        command = ["claude", "-p", prompt, "--model", self.config.MODEL, "--effort", self.config.EFFORT,
                   "--tools", "", "--allowedTools", f"mcp__{SERVER}", "--strict-mcp-config", "--mcp-config", json.dumps(mcp),
                   "--setting-sources", "", "--no-session-persistence", "--max-turns", str(self.config.AGENT_MAX_TURNS),
                   "--output-format", "stream-json", "--verbose"]
        if system:
            command += ["--append-system-prompt", system]
        return command

    def run(self, prompt: str, mcp_url: str, token: str, system: str = "") -> AgentRun:
        """Runs the agent to the end (or the timeout) in an empty folder; returns what it did."""
        work = Path(tempfile.mkdtemp(prefix="seeker_agent_"))
        folder, config_dir = work / "work", work / "claude"
        folder.mkdir()
        config_dir.mkdir()
        env = {**os.environ, "CLAUDE_CONFIG_DIR": str(config_dir), "CLAUDE_CODE_OAUTH_TOKEN": oauth_token(self.config)}
        env.pop("ANTHROPIC_API_KEY", None)  # Signs in with the token, never an API key
        started = time.time()
        try:
            done = subprocess.run(self.command(prompt, mcp_url, token, system), cwd=folder, env=env,
                                  capture_output=True, text=True, timeout=self.config.AGENT_TIMEOUT_S,
                                  stdin=subprocess.DEVNULL)
            run = parse_stream(done.stdout)
            if not run.ok and not run.error:
                run.error = (done.stderr or run.final_text)[-500:]
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            run = parse_stream(out)
            run.ok, run.error = False, f"timed out after {self.config.AGENT_TIMEOUT_S:.0f}s"
        finally:
            shutil.rmtree(work, ignore_errors=True)
        run.seconds = time.time() - started
        return run

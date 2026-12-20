import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from pneuma_seeker.agents.base import SERVER, AgentRun
from pneuma_seeker.config import Config

# Lists Goose's own extensions, all disabled in the agent's profile.
GOOSE_EXTENSIONS = {"developer": "builtin", **{name: "platform" for name in (
    "summarize apps code_execution orchestrator todo extensionmanager analyze tom skills scheduler summon chatrecall"
).split()}}


def profile(config: Config, mcp_url: str, token: str) -> dict:
    """Returns the agent's Goose profile: Pneuma-Seeker's endpoint as the one enabled extension."""
    extensions = {name: {"enabled": False, "type": kind, "name": name, "description": "", "display_name": name,
                         "bundled": True} for name, kind in GOOSE_EXTENSIONS.items()}
    extensions[SERVER] = {"enabled": True, "type": "streamable_http", "name": SERVER, "description": "Pneuma-Seeker",
                          "uri": mcp_url, "headers": {"Authorization": f"Bearer {token}"},
                          "timeout": int(config.AGENT_TIMEOUT_S), "bundled": None}
    return {"GOOSE_TELEMETRY_ENABLED": False, "GOOSE_MODE": "auto", "GOOSE_THINKING_EFFORT": config.EFFORT,
            "active_provider": config.PROVIDER,
            "providers": {config.PROVIDER: {"enabled": True, "model": config.MODEL, "configured": True}},
            "extensions": extensions}


def parse_stream(stdout: str) -> AgentRun:
    """
    Returns the run's last message, turns and tokens from Goose's stream-json output, where a message arrives
    in chunks sharing its id; the stream kept for the logs is the rebuilt messages, one per line.
    """
    messages: list[dict] = []
    complete: dict = {}
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "complete":
            complete = event
        elif event.get("type") == "message":
            message = event["message"]
            last = messages[-1] if messages else None
            if last is not None and message.get("id") and message["id"] == last.get("id"):
                for part in message.get("content", []):
                    prev = last["content"][-1] if last["content"] else None
                    kind = part.get("type")
                    if kind in ("text", "thinking") and prev and prev.get("type") == kind:
                        prev[kind] = prev.get(kind, "") + part.get(kind, "")
                    else:
                        last["content"].append(part)
            else:
                messages.append({"id": message.get("id"), "role": message.get("role"),
                                 "content": list(message.get("content", []))})
    final = ""
    for message in reversed(messages):
        texts = [c.get("text", "") for c in message["content"] if c.get("type") == "text"]
        if message["role"] == "assistant" and any(t.strip() for t in texts):
            final = "".join(texts)
            break
    read = complete.get("cache_read_input_tokens") or 0
    write = complete.get("cache_write_input_tokens") or 0
    return AgentRun(
        ok=bool(complete),
        final_text=final.strip(),
        turns=sum(1 for m in messages if m["role"] == "assistant"),
        # Counts cached and cache-written tokens inside input, as AgentRun does.
        tokens={"input": complete.get("input_tokens") or 0, "cached_input": read, "cache_write": write,
                "output": complete.get("output_tokens") or 0},
        cost_usd=complete.get("cost_usd"),
        error="" if complete else "no complete event",
        stream="\n".join(json.dumps(m, ensure_ascii=False) for m in messages),
    )


class GooseAgent:
    """Starts one Goose run per task, connected to one Pneuma-Seeker MCP endpoint."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def command(self, prompt: str, system: str = "") -> list[str]:
        command = ["goose", "run", "--no-session", "--provider", self.config.PROVIDER,
                   "--model", self.config.MODEL, "--max-turns", str(self.config.AGENT_MAX_TURNS),
                   "--output-format", "stream-json", "-t", prompt]
        if system:
            command += ["--system", system]
        return command

    def run(self, prompt: str, mcp_url: str, token: str, system: str = "") -> AgentRun:
        """Runs the agent to the end (or the timeout) in an empty folder; returns what it did."""
        work = Path(tempfile.mkdtemp(prefix="seeker_goose_")).resolve()  # Resolves the path, since Goose needs an absolute XDG_CONFIG_HOME
        folder, config_home = work / "work", work / "config"
        folder.mkdir()
        (config_home / "goose").mkdir(parents=True)
        (config_home / "goose" / "config.yaml").write_text(json.dumps(profile(self.config, mcp_url, token), indent=1))
        env = {**os.environ, "XDG_CONFIG_HOME": str(config_home), "GOOSE_MODE": "auto",
               "GOOSE_THINKING_EFFORT": self.config.EFFORT}
        for key in [k for k, v in env.items() if k.endswith("_API_KEY") and not v]:
            env.pop(key)  # Drops empty keys, which would hide the one Goose keeps in the keychain
        started = time.time()
        proc = subprocess.Popen(self.command(prompt, system), cwd=folder, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, start_new_session=True)
        try:
            out, err = proc.communicate(timeout=self.config.AGENT_TIMEOUT_S)
            run = parse_stream(out)
            if proc.returncode != 0:
                run.ok = False
                run.error = run.error or (err or "")[-500:] or f"Goose exited with {proc.returncode}"
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            out, _ = proc.communicate()
            run = parse_stream(out or "")
            run.ok, run.error = False, f"timed out after {self.config.AGENT_TIMEOUT_S:.0f}s"
        finally:
            shutil.rmtree(work, ignore_errors=True)
        run.seconds = time.time() - started
        return run

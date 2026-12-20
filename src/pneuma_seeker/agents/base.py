from dataclasses import dataclass, field

from pneuma_seeker.config import Config

SERVER = "seeker"  # Names the MCP server inside the agent


@dataclass
class AgentRun:
    ok: bool
    final_text: str = ""  # Holds the agent's last message
    turns: int | None = None
    tokens: dict = field(default_factory=lambda: {"input": 0, "cached_input": 0, "cache_write": 0, "output": 0})
    cost_usd: float | None = None
    seconds: float = 0.0
    error: str = ""
    stream: str = ""  # Keeps the harness's output for the logs

    def summary(self) -> dict:
        return {"ok": self.ok, "turns": self.turns, "tokens": self.tokens, "cost_usd": self.cost_usd,
                "seconds": round(self.seconds, 1), "error": self.error}


def make_agent(config: Config):
    """Returns the agent harness HARNESS names; each has run(prompt, mcp_url, token, system) -> AgentRun."""
    if config.HARNESS == "claude_code":
        from pneuma_seeker.agents.claude_code import ClaudeCodeAgent
        return ClaudeCodeAgent(config)
    if config.HARNESS == "goose":
        from pneuma_seeker.agents.goose import GooseAgent
        return GooseAgent(config)
    raise ValueError(f"Unknown HARNESS {config.HARNESS!r}: use claude_code or goose.")

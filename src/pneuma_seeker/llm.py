import threading
from dataclasses import dataclass, field

from openai import Omit, OpenAI

from pneuma_seeker.config import Config


@dataclass
class Usage:
    input: int = 0  # Counts every input token, cached and cache-written ones included
    cached_input: int = 0
    cache_write: int = 0
    output: int = 0
    calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, usage) -> None:
        if usage is None:
            return
        details = getattr(usage, "prompt_tokens_details", None)
        with self._lock:
            self.input += usage.prompt_tokens or 0
            self.output += usage.completion_tokens or 0
            self.cached_input += getattr(details, "cached_tokens", 0) or 0
            self.cache_write += getattr(details, "cache_write_tokens", 0) or 0
            self.calls += 1


class Counted:
    """Counts an LLM's calls in `usage` too, e.g. one chat's share of a shared model."""

    def __init__(self, llm: "LLM", usage: Usage) -> None:
        self.llm, self.usage = llm, usage

    def chat(self, system: str, user: str, json_mode: bool = False, effort: str | None = None) -> str:
        return self.llm.chat(system, user, json_mode, effort, usage=self.usage)


class LLM:
    """Sends chat messages to an OpenAI-compatible API and counts the tokens it used."""

    def __init__(self, config: Config) -> None:
        if not config.MODEL:
            raise ValueError("Set MODEL (and PROVIDER, with its API key) in the environment or .env.")
        self.config = config
        self.client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)
        self.usage = Usage()

    def chat(self, system: str, user: str, json_mode: bool = False, effort: str | None = None,
             usage: Usage | None = None) -> str:
        """Returns the model's reply to one system and one user message; counts its tokens, also in `usage`."""
        response = self.client.chat.completions.create(
            model=self.config.MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            reasoning_effort=effort or self.config.EFFORT or Omit(),  # type: ignore[arg-type]
            response_format={"type": "json_object"} if json_mode else Omit(),
            seed=42,
        )
        self.usage.add(getattr(response, "usage", None))
        if usage is not None:
            usage.add(getattr(response, "usage", None))
        return response.choices[0].message.content or ""

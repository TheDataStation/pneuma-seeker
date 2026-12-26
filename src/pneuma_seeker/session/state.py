import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pneuma_seeker.session.information_needs import InformationNeed, InformationNeeds

_LOGGED_CHARS = 4000  # Keeps this many characters of a tool's outcome in the log


@dataclass
class Session:
    chat_id: str
    datasets: list[str]  # Lists the datasets this chat may use
    question: str = ""
    needs: InformationNeeds = field(default_factory=InformationNeeds)
    T: dict[str, list[str]] = field(default_factory=dict)
    column_descriptions: dict[str, dict[str, str]] = field(default_factory=dict)
    column_sources: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    view_descriptions: dict[str, str] = field(default_factory=dict)  # Says which rows each view of T holds
    S: str = ""
    state_version: int = 0
    t_version: int = 0
    materialized_version: int | None = None  # Records the t_version the views of T were materialized for
    executed_version: int | None = None  # Records the state_version S last ran on
    result_preview: str = ""
    answer: str | None = None
    warned_pitfalls: set = field(default_factory=set)  # Remembers data notes already given
    materializer_task: dict | None = None  # Holds the Materializer's task while it runs
    agent_runs: list[dict] = field(default_factory=list)  # Records the agents started for this chat, with their usage
    model_usage: dict = field(default_factory=lambda: {"input": 0, "cached_input": 0, "cache_write": 0, "output": 0,
                                                       "calls": 0})  # Counts Pneuma-Seeker's own model calls for this chat
    events: list[dict] = field(default_factory=list)
    user_id: str = ""  # Names the chat's owner, for chats started from the UI
    title: str = ""
    messages: list[dict] = field(default_factory=list)  # Holds the conversation, as {"role", "content"}
    updated_at: float = field(default_factory=time.time)
    outputs: list[str] = field(default_factory=list, repr=False)  # Keeps long tool replies whole, for paging (not saved)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def materialized(self) -> bool:
        return bool(self.T) and self.materialized_version == self.t_version

    def executed(self) -> bool:
        return bool(self.S) and self.executed_version == self.state_version

    def discovered(self) -> bool:
        """Returns whether the Conductor has looked at tables yet (a list_tables or discover_tables that worked)."""
        return any(e["ok"] and e["role"] == "conductor" and e["tool"] in ("list_tables", "discover_tables")
                   for e in self.events)

    def log(self, role: str, tool: str, args: dict, ok: bool, outcome: str) -> None:
        self.events.append({"time": round(time.time(), 3), "role": role, "tool": tool, "args": args, "ok": ok,
                            "outcome": outcome if len(outcome) <= _LOGGED_CHARS else outcome[:_LOGGED_CHARS] + "…"})

    def to_dict(self) -> dict[str, Any]:
        return {
            "chat_id": self.chat_id, "datasets": self.datasets, "question": self.question,
            "information_needs": {str(i): {"text": n.text, "evidence": n.evidence, "reading": n.reading}
                                  for i, n in self.needs.needs.items()},
            "T": self.T, "column_descriptions": self.column_descriptions, "column_sources": self.column_sources,
            "view_descriptions": self.view_descriptions, "S": self.S, "materialized": self.materialized(), "executed": self.executed(),
            "result_preview": self.result_preview, "answer": self.answer, "agent_runs": self.agent_runs,
            "model_usage": self.model_usage,
            "events": self.events,
            "user_id": self.user_id, "title": self.title, "messages": self.messages, "updated_at": self.updated_at,
            "versions": [self.state_version, self.t_version, self.materialized_version, self.executed_version],
            "warned_pitfalls": [list(w) for w in self.warned_pitfalls],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        """Rebuilds a saved session (long tool replies are not saved, so they cannot be paged again)."""
        session = cls(data["chat_id"], data["datasets"], data.get("question", ""))
        session.needs = InformationNeeds()
        for number, need in data.get("information_needs", {}).items():
            session.needs.needs[int(number)] = InformationNeed(need["text"], need["evidence"], need["reading"])
        for key in ("T", "column_descriptions", "column_sources", "view_descriptions", "S", "result_preview", "answer", "agent_runs",
                    "model_usage", "events", "user_id", "title", "messages", "updated_at"):
            if key in data:
                setattr(session, key, data[key])
        versions = data.get("versions") or [0, 0, None, None]
        session.state_version, session.t_version, session.materialized_version, session.executed_version = versions
        session.warned_pitfalls = {tuple(w) for w in data.get("warned_pitfalls", [])}
        return session


class Sessions:
    """Keeps the server's sessions, by chat."""

    def __init__(self, root: Path) -> None:
        self.root = root / "sessions"
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self, chat_id: str, datasets: list[str], question: str = "") -> Session:
        with self._lock:
            if chat_id in self._sessions:
                raise ValueError(f"Chat {chat_id!r} already exists.")
            session = self._sessions[chat_id] = Session(chat_id, list(datasets), question)
        self.save(session)
        return session

    def get(self, chat_id: str) -> Session | None:
        """Returns the chat's session, read back from its file after a restart, or None."""
        with self._lock:
            if chat_id not in self._sessions:
                path = self.root / f"{chat_id}.json"
                if not path.exists():
                    return None
                self._sessions[chat_id] = Session.from_dict(json.loads(path.read_text()))
            return self._sessions[chat_id]

    def of_user(self, user_id: str) -> list[dict]:
        """Returns {"id", "title", "updated_at"} of a user's chats, newest first."""
        found = []
        for path in self.root.glob("*.json") if self.root.exists() else []:
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if data.get("user_id") == user_id:
                found.append({"id": data["chat_id"], "title": data.get("title") or "New chat",
                              "updated_at": data.get("updated_at", 0)})
        return sorted(found, key=lambda c: c["updated_at"], reverse=True)

    def delete(self, chat_id: str) -> None:
        self.remove(chat_id)
        (self.root / f"{chat_id}.json").unlink(missing_ok=True)

    def remove(self, chat_id: str) -> None:
        with self._lock:
            self._sessions.pop(chat_id, None)

    def save(self, session: Session) -> None:
        """Writes the session so a reader never sees half a file."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{session.chat_id}.json"
        staging = path.with_suffix(".json.tmp")
        with session.lock:
            staging.write_text(json.dumps(session.to_dict(), indent=1, ensure_ascii=False, default=str))
        os.replace(staging, path)

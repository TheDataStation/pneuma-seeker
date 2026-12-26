import json
import threading
import time
import uuid
from collections.abc import Iterator

from pandas import DataFrame

from pneuma_seeker.agents.base import make_agent
from pneuma_seeker.agents.skills import skill
from pneuma_seeker.data.connectors import quote_ident
from pneuma_seeker.session.state import Session
from pneuma_seeker.tools.conductor import RESULT_TABLE

PREVIEW_ROWS = 20
POLL_S = 0.5
STEP_LABELS = {
    "set_information_needs": "Listing what the answer depends on",
    "list_accessible_datasets": "Looking at the datasets",
    "list_tables": "Listing tables",
    "discover_tables": "Searching for tables",
    "probe": "Checking the data",
    "define_state": "Defining the tables and script",
    "materialize": "Building the tables and running the script",
    "read_result": "Reading a long result",
    "answer": "Answering",
    "run_python": "Materializer: filling a table",
}


def rows(frame: DataFrame) -> list[dict]:
    """Returns a frame's rows as JSON-safe dicts."""
    return json.loads(frame.to_json(orient="records", date_format="iso", default_handler=str))


def step_text(event: dict) -> str:
    """Describes a tool call for the chat's live log."""
    label = STEP_LABELS.get(event["tool"], event["tool"])
    need = event["args"].get("information_need")
    if event["tool"] == "probe" and need is not None:
        label += f" (information need {need})"
    return label + ("" if event["ok"] else " (refused or failed)")


def prompt_for(session: Session, message: str) -> str:
    """Returns the Conductor's prompt: the message, after the conversation so far on later turns."""
    if not session.messages:
        return message
    earlier = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in session.messages)
    return (f"Earlier in this chat:\n\n{earlier}\n\nThe chat's information needs, T and S carry over: revise what "
            f"the new message changes, then answer it.\n\nNew message: {message}")


class Chats:
    """Runs the UI's chats on a server: one Conductor agent per message, its steps streamed as they happen."""

    def __init__(self, server) -> None:
        self.server = server  # Takes the PneumaSeekerServer (config, sessions, workspaces, tokens)

    def start(self, user: dict, datasets: list[str], chat_id: str | None = None) -> Session:
        session = self.server.sessions.create(chat_id or uuid.uuid4().hex, datasets)
        session.user_id = user["user_id"]
        return session

    def turn(self, session: Session, message: str) -> Iterator[dict]:
        """Runs one message through the Conductor; yields log events, then the answer, then done."""
        prompt = prompt_for(session, message)
        with session.lock:
            session.messages.append({"role": "user", "content": message})
            session.title = session.title or message[:80]
            session.question = session.question or message
            session.answer = None
        token = self.server.issue_token(session.chat_id, "conductor")
        outcome: dict = {}

        def work() -> None:
            outcome["run"] = make_agent(self.server.config).run(
                prompt, f"{self.server.config.SEEKER_URL}/conductor/", token, system=skill("conductor"))

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        seen = len(session.events)
        try:
            while worker.is_alive() or seen < len(session.events):
                while seen < len(session.events):
                    yield {"sender": "log", "text": step_text(session.events[seen]), "time_stamp": time.time()}
                    seen += 1
                worker.join(POLL_S)
        finally:
            self.server.revoke_token(token)
        run = outcome.get("run")
        answer = session.answer or (run.final_text.strip() if run and session.executed() else "")
        if not answer:
            answer = "I could not finish an answer" + (f": {run.error}" if run and run.error else ".")
        with session.lock:
            session.messages.append({"role": "assistant", "content": answer})
            session.updated_at = time.time()
        self.server.sessions.save(session)
        yield {"sender": "assistant", "text": answer, "time_stamp": time.time()}
        yield {"sender": "done", "text": "", "time_stamp": time.time()}

    def state(self, session: Session) -> dict:
        """Returns what the inspector shows: information needs, T (with previews), S and the steps' code."""
        previews: dict[str, list[dict]] = {t: [] for t in session.T}
        if session.materialized():
            workspace = self.server.workspaces.get(session.chat_id)
            for table in session.T:
                try:
                    previews[table] = rows(workspace.execute(f"SELECT * FROM {quote_ident(table)} LIMIT {PREVIEW_ROWS}"))
                except Exception:
                    previews[table] = []
        steps = [f"# {e['role']}: {e['tool']}\n{e['args'].get('code', '')}".strip()
                 for e in session.events if e["tool"] in ("probe", "run_python") and e["ok"]]
        needs = [{"number": i, "text": n.text, "evidence": n.evidence, "reading": n.reading}
                 for i, n in session.needs.needs.items()]
        return {
            "state": {"T": previews, "S": session.S or None, "column_descriptions": session.column_descriptions,
                      "column_sources": session.column_sources, "view_descriptions": session.view_descriptions,
                      "is_T_materialized": session.materialized(),
                      "is_S_executed": session.executed(), "information_needs": needs},
            "prov_steps": steps,
            "retrieved_tables": {},
            "dataset_name": session.datasets[0] if len(session.datasets) == 1 else None,
        }

    def result_rows(self, session: Session) -> list[dict]:
        """Returns S's result as rows."""
        if not session.executed():
            return []
        workspace = self.server.workspaces.get(session.chat_id)
        try:
            return rows(workspace.execute(f"SELECT * FROM {quote_ident(RESULT_TABLE)} LIMIT 1000"))
        except Exception:
            return [{"result": session.result_preview}]

    def relation(self, session: Session, table: str, dataset: str | None) -> str:
        """Returns the SQL relation of a chat table (a table of T or S's result) or a dataset table. Raises KeyError."""
        workspace = self.server.workspaces.get(session.chat_id)
        if dataset:
            if dataset not in session.datasets:
                raise KeyError(dataset)
            workspace.attach(dataset)
            return f'{dataset}.{quote_ident(table)}'
        if table not in session.T and table != RESULT_TABLE:
            raise KeyError(table)
        return quote_ident(table)


def query_table(workspace, relation: str, limit: int, offset: int, order_by: str | None, order_dir: str,
                search: str | None) -> dict:
    """Returns a page of a relation's rows, its row count and its columns, optionally sorted and searched."""
    columns = list(workspace.execute(f"DESCRIBE SELECT * FROM {relation}")["column_name"])
    where, params = "", []
    if search:
        where = " WHERE " + " OR ".join(f"CAST({quote_ident(c)} AS VARCHAR) ILIKE ?" for c in columns)
        params = [f"%{search}%"] * len(columns)
    order = ""
    if order_by in columns:
        order = f" ORDER BY {quote_ident(order_by)} {'DESC' if order_dir.lower() == 'desc' else 'ASC'}"
    total = int(workspace.execute(f"SELECT count(*) FROM {relation}{where}", params).iloc[0, 0])
    page = workspace.execute(f"SELECT * FROM {relation}{where}{order} LIMIT {int(limit)} OFFSET {int(offset)}", params)
    return {"rows": rows(page), "total_count": total, "columns": columns}

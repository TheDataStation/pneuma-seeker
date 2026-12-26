from collections import defaultdict
from typing import Any

from pneuma_seeker.agents.skills import skill
from pneuma_seeker.config import Config
from pneuma_seeker.data.connectors import quote_ident
from pneuma_seeker.data.workspace import Workspace, Workspaces
from pneuma_seeker.discovery.index import Discovery
from pneuma_seeker.session.state import Session, Sessions
from pneuma_seeker.text import dataframe_to_text
from pneuma_seeker.tools import pages
from pneuma_seeker.tools.run import render, run_python

PREVIEW_ROWS = 5

Outcome = tuple[bool, str]


def check_tables(workspace: Workspace, T: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """Returns (what is wrong with the views of T in the workspace, each good view's shape and first rows)."""
    problems, shown = [], []
    for table, columns in T.items():
        try:
            have = list(workspace.execute(f"DESCRIBE {quote_ident(table)}")["column_name"])
        except Exception:
            problems.append(f"{table} was not created")
            continue
        if lacking := [c for c in columns if c not in have]:
            problems.append(f"{table} is missing the columns {', '.join(lacking)}")
            continue
        rows = workspace.execute(f"SELECT count(*) AS n FROM {quote_ident(table)}").iloc[0, 0]
        head = workspace.execute(f"SELECT * FROM {quote_ident(table)} LIMIT {PREVIEW_ROWS}")
        shown.append(f"{table}: {rows} rows\n{dataframe_to_text(head)}")
    return problems, shown


def task_text(discovery: Discovery, task: dict) -> str:
    """Returns the Materializer's task: T's specification and the source tables' schemas."""
    lines = ["Materialize these views (T):"]
    for table, columns in task["T"].items():
        rows = (task.get("view_descriptions") or {}).get(table, "")
        lines.append(f'"{table}":' + (f" {rows}" if rows else ""))
        for c in columns:
            described = (task["column_descriptions"].get(table) or {}).get(c, "")
            sources = (task["column_sources"].get(table) or {}).get(c, [])
            lines.append(f"  - {c}" + (f": {described}" if described else "")
                         + (f" (from {', '.join(sources)})" if sources else " (computed)"))
    by_dataset: dict[str, set[str]] = defaultdict(set)
    for columns in task["column_sources"].values():
        for sources in columns.values():
            for source in sources:
                parts = source.split(".")
                if len(parts) >= 2:
                    by_dataset[parts[0]].add(parts[1])
    if by_dataset:
        lines.append("\nSource tables:")
    for dataset, tables in sorted(by_dataset.items()):
        for t in discovery.describe(dataset, sorted(tables)):
            lines.append(f'{dataset}."{t["table"]}"' + (f": {t['description']}" if t["description"] else ""))
            lines += [f"  - {c['name']} ({c['type']})" + (f": {c['description']}" if c["description"] else "")
                      for c in t["columns"]]
    return "\n".join(lines)


class MaterializerTools:
    """Provides the Materializer's tools over a server's workspaces and sessions."""

    def __init__(self, config: Config, workspaces: Workspaces, sessions: Sessions, discovery: Discovery) -> None:
        self.config, self.workspaces, self.sessions, self.discovery = config, workspaces, sessions, discovery

    def call(self, session: Session, tool: str, args: dict[str, Any]) -> Outcome:
        """Runs a tool for the session, logs it and saves the session."""
        fn = {"run_python": self.run_python, "read_result": self.read_result}.get(tool)
        if fn is None:
            return False, f"Unknown tool {tool!r}."
        with session.lock:
            if session.materializer_task is None:
                ok, text = False, "There is nothing to materialize now."
            else:
                try:
                    ok, text = fn(session, **args)
                except TypeError as exc:
                    ok, text = False, f"Invalid arguments for {tool}: {exc}"
            if tool != "read_result":
                text = pages.paged(session, text)
            session.log("materializer", tool, args, ok, text)
        self.sessions.save(session)
        return ok, text

    def run_python(self, session: Session, code: str) -> Outcome:
        workspace = self.workspaces.get(session.chat_id)
        run = run_python(workspace, code, {"save": lambda df, view: workspace.save_frame(view, df)}, require_result=False)
        if not run.ok:
            return False, render(run)
        problems, _ = check_tables(workspace, session.materializer_task["T"])
        status = ("All views of T now exist with their columns. Check them, then end with your report." if not problems
                  else "Still to do: " + "; ".join(problems) + ".")
        return True, f"{status}\n\n{render(run)}"

    def read_result(self, session: Session, output: int, offset: int = 0) -> Outcome:
        return pages.read_result(session, output, offset)


class AgentMaterializer:
    """Materializes T by starting a Materializer agent connected to the server's Materializer endpoint."""

    def __init__(self, server, agent) -> None:
        self.server, self.agent = server, agent  # Takes the server (tokens, sessions, discovery) and an agent with run()

    def __call__(self, session: Session, workspace: Workspace, task: dict) -> str:
        """Runs the agent with the task in its prompt; returns its report (its last message)."""
        with session.lock:
            session.materializer_task = task
        token = self.server.issue_token(session.chat_id, "materializer")
        try:
            run = self.agent.run(task_text(self.server.discovery, task), f"{self.server.config.SEEKER_URL}/materializer/",
                                 token, system=skill("materializer"))
        finally:
            self.server.revoke_token(token)
            with session.lock:
                session.materializer_task = None
        with session.lock:
            session.agent_runs.append({"role": "materializer", **run.summary()})
        report = run.final_text.strip()
        return report if run.ok and report else f"The Materializer stopped ({run.error or 'no report'}): {report[-500:]}"

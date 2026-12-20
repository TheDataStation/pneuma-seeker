import re
from collections.abc import Callable
from typing import Any

from pneuma_seeker.config import Config
from pneuma_seeker.data.catalog import Catalog
from pneuma_seeker.data.connectors import quote_ident
from pneuma_seeker.data.workspace import Workspace, Workspaces
from pneuma_seeker.discovery.index import Discovery
from pneuma_seeker.llm import Usage
from pneuma_seeker.pitfalls.data_pitfalls import NOTE, DataPitfalls, mentions, notes, variant_misses
from pneuma_seeker.session.information_needs import ASKED_ENOUGH, InformationNeeds
from pneuma_seeker.session.state import Session, Sessions
from pneuma_seeker.tools import pages
from pneuma_seeker.tools.materializer import check_tables
from pneuma_seeker.tools.run import render, run_python

DATASET_TABLES_SHOWN = 6  # Shows this many table names for a large dataset without a description
FAMILY_NAMES_SHOWN = 12  # Shows this many names of a family of same-shaped tables
RESULT_TABLE = "s_result"  # Keeps S's whole result in this workspace table

# Materializes the views of T (the Materializer agent) and returns its report.
Materializer = Callable[[Session, Workspace, dict], str]

Outcome = tuple[bool, str]
_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class ConductorTools:
    """Provides the Conductor's tools over a server's catalog, workspaces and sessions."""

    def __init__(self, config: Config, catalog: Catalog, workspaces: Workspaces, sessions: Sessions,
                 discovery: Discovery, materializer: Materializer | None = None) -> None:
        self.config, self.catalog, self.workspaces, self.sessions = config, catalog, workspaces, sessions
        self.discovery = discovery
        self.pitfalls = DataPitfalls(config, catalog)
        self.materializer = materializer
        self._tables: dict[str, list[str]] = {}

    def call(self, session: Session, tool: str, args: dict[str, Any]) -> Outcome:
        """Runs a tool for the session, logs it and saves the session."""
        fn = getattr(self, tool, None)
        if tool.startswith("_") or tool == "call" or not callable(fn):
            return False, f"Unknown tool {tool!r}."
        # Releases the session's lock while materialize waits for the Materializer agent.
        lock = session.lock if tool != "materialize" else _NoLock()
        with lock:
            try:
                ok, text = fn(session, **args)
            except TypeError as exc:  # Catches wrong or missing arguments
                ok, text = False, f"Invalid arguments for {tool}: {exc}"
            if tool != "read_result":
                text = pages.paged(session, text)
        with session.lock:
            session.log("conductor", tool, args, ok, text)
        self.sessions.save(session)
        return ok, text


    def _workspace(self, session: Session) -> Workspace:
        return self.workspaces.get(session.chat_id)

    def _table_names(self, dataset: str) -> list[str]:
        if dataset not in self._tables:
            self._tables[dataset] = self.catalog.table_names(dataset)
        return self._tables[dataset]

    def _allowed(self, session: Session, dataset: str) -> str | None:
        if dataset not in session.datasets:
            return f"Dataset {dataset!r} is not one this chat can use. It can use: {', '.join(session.datasets)}."
        return None

    def list_accessible_datasets(self, session: Session) -> Outcome:
        """Lists the datasets this chat may use, each with its description."""
        lines = []
        for name in session.datasets:
            described = self.catalog.descriptions(name)["dataset"]
            if not described:  # Shows the table names when the dataset has no description
                names = self._table_names(name)
                limit = len(names) if len(names) <= self.config.LIST_TABLES_MAX else DATASET_TABLES_SHOWN
                shown = ", ".join(names[:limit]) + (", …" if len(names) > limit else "")
                described = f"(no description) {len(names)} table{'s' if len(names) != 1 else ''}: {shown}"
            lines.append(f"- {name}: {described}")
        return True, "Datasets this chat can use (in SQL, write a table as <dataset>.\"<table>\"):\n" + "\n".join(lines)

    def list_tables(self, session: Session, dataset: str) -> Outcome:
        """Lists every table of a dataset with its columns; a dataset of more than LIST_TABLES_MAX tables is searched instead."""
        if error := self._allowed(session, dataset):
            return False, error
        names = self._table_names(dataset)
        if len(names) > self.config.LIST_TABLES_MAX:
            return False, (f"{dataset} has {len(names)} tables, which is too many to list. Search it with discover_tables "
                           f"instead, using a query in the data's terms and datasets [\"{dataset}\"].")
        return True, self._render_tables(self.discovery.describe(dataset, names))

    def discover_tables(self, session: Session, query: str, datasets: str | list[str], k: int = 10) -> Outcome:
        """Finds the tables of each named dataset relevant to the query, each dataset searched on its own."""
        datasets = [datasets] if isinstance(datasets, str) else list(datasets or [])
        if not datasets:
            return False, "Name the datasets to search. list_accessible_datasets lists them."
        for name in datasets:
            if error := self._allowed(session, name):
                return False, error
        blocks = []
        for name in datasets:
            usage = Usage()
            try:
                found = self.discovery.discover(query, name, k=k, seed=session.chat_id, usage=usage)["tables"]
            finally:
                for key in session.model_usage:
                    session.model_usage[key] += getattr(usage, key)
            blocks.append(f"In {name}:\n" + (self._render_tables(found) if found else
                                               "No table looks relevant. Try other words, or use list_tables."))
        return True, "\n\n".join(blocks)

    @staticmethod
    def _render_tables(tables: list[dict]) -> str:
        """
        Renders tables for the agent: tables of a dataset with identical columns as one family (its size, a
        sample of its names, the columns once), so a dataset split into many same-shaped tables stays readable.
        """
        families: dict[tuple, list[dict]] = {}
        for t in tables:
            key = (t["dataset"], tuple((c["name"], c["type"]) for c in t["columns"]))
            families.setdefault(key, []).append(t)
        blocks = []
        for (dataset, _), members in families.items():
            first = members[0]
            if len(members) == 1:
                head = f'{dataset}."{first["table"]}"' + (f": {first['description']}" if first["description"] else "")
            else:
                names = [m["table"] for m in members]
                shown = names if len(names) <= FAMILY_NAMES_SHOWN else (
                    names[:FAMILY_NAMES_SHOWN - 2] + ["…"] + names[-2:])
                head = (f"{dataset}: a family of {len(names)} tables with the same columns. Query each one as "
                        f'{dataset}."<name>". Names: ' + ", ".join(shown)
                        + (f"\n  (To list all the names, probe: SELECT view_name FROM duckdb_views() WHERE database_name = "
                           f"'{dataset}' AND view_name LIKE '<pattern>')" if len(names) > FAMILY_NAMES_SHOWN else "")
                        + (f"\n  Description (of {names[0]}): {first['description']}" if first["description"] else ""))
            lines = [head] + [f"  - {c['name']} ({c['type']})" + (f": {c['description']}" if c["description"] else "")
                              for c in first["columns"]]
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)


    def set_information_needs(self, session: Session, needs: dict[str, str | None] | list[str]) -> Outcome:
        """Sets the list (a list of texts), or revises it ({number: text, or null to drop})."""
        if not session.discovered():
            return False, ("Find the tables first, with list_tables or discover_tables. Then write the information "
                           "needs in the data's terms: its tables, columns and values.")
        if isinstance(needs, list):
            if session.needs:
                return False, ("The information needs are already set. To change them, pass changes by number, "
                               "for example {\"2\": \"new text\", \"3\": null}.")
            session.needs = InformationNeeds([t for t in needs if isinstance(t, str)])
        elif error := session.needs.revise(needs):
            return False, error
        if not session.needs:
            return False, "The list of information needs is empty."
        return True, "Information needs:\n" + session.needs.render()

    def probe(self, session: Session, information_need: int | list[int], code: str) -> Outcome:
        """Runs Python against the data; records the result as evidence for the information need(s)."""
        numbers = information_need if isinstance(information_need, list) else [information_need]
        if not session.needs:
            return False, "Set the information needs first, with set_information_needs."
        unknown = [n for n in numbers if not (isinstance(n, int) and n in session.needs.needs)]
        if unknown or not numbers:
            return False, f"information_need must be the number of a current information need: {', '.join(map(str, session.needs.needs))}."
        for n in numbers:
            need = session.needs.needs[n]
            if not need.reading and len(need.evidence) >= ASKED_ENOUGH:
                return False, (f"Information need {n} has already been probed {len(need.evidence)} times, which is "
                               "the most allowed. Now state its reading: what you conclude from the evidence "
                               f"(define_state with readings {{\"{n}\": \"...\"}}). If this probe checks "
                               "something new, first add it as a new information need with set_information_needs, "
                               "then probe that.")
        workspace = self._workspace(session)
        read = self._attach_mentioned(session, workspace, code)
        run = run_python(workspace, code)
        if not run.ok:
            return False, "The probe failed, so it was not recorded as evidence: " + render(run)
        shown = render(run)
        # Puts the values a filter misses first, in place of the general note on those columns.
        missed, covered = variant_misses(code, read, self.pitfalls.load, workspace.execute, session.warned_pitfalls)
        session.warned_pitfalls.update(covered)
        found = missed + notes(code, read, self.pitfalls.load, self.config.DATA_NOTE_KINDS, session.warned_pitfalls,
                               self.config.DATA_NOTES_MAX)
        recorded = session.needs.record([{"answer": shown, "need": numbers, "notes": found}])
        text = shown
        if found:
            text += f"\n\nData notes. {NOTE}\n" + "\n".join(f"- {n}" for n in found)
        if recorded:
            text += f"\n\nRecorded as evidence for information need(s) {', '.join(map(str, recorded))}."
        return True, text

    def _attach_mentioned(self, session: Session, workspace: Workspace, code: str) -> list[tuple[str, str]]:
        """Attaches the chat's datasets the code names; returns the (dataset, table) pairs it reads."""
        read = []
        for dataset in session.datasets:
            if not mentions(code, dataset):
                continue
            workspace.attach(dataset)
            read += [(dataset, t) for t in self._table_names(dataset)
                     if mentions(code, t) or f"{dataset}.{t}".lower() in code.lower()]  # Counts shop.orders as well as shop."orders"
        return read


    def define_state(self, session: Session, T: dict[str, list[str]] | None = None,
                     column_descriptions: dict[str, dict[str, str]] | None = None,
                     column_sources: dict[str, dict[str, list[str]]] | None = None,
                     S: str | None = None, readings: dict[str, str] | None = None) -> Outcome:
        """Records readings, and defines T (with its columns' descriptions and sources) and S, or some of them."""
        if T is None and S is None and not readings:
            return False, "Give readings, T (with column_descriptions and column_sources), S, or several of them."
        if T is not None:
            if error := self._check_T(session, T, column_descriptions, column_sources):
                return False, error
        if S is not None:
            try:
                compile(S, "<S>", "exec")
            except SyntaxError as exc:
                first = S.split(None, 1)[0].upper() if S.strip() else ""
                hint = " S runs as Python, so run SQL through sql(\"...\")." if first in ("SELECT", "WITH") else ""
                return False, f"S is not valid Python: {exc}.{hint}"
        if readings and (error := session.needs.set_readings(readings)):
            return False, error
        if T is None and S is None:
            return True, "Readings recorded.\n" + session.needs.render()
        complete = bool(T if T is not None else session.T) and bool(S if S is not None else session.S)
        if complete and (unsettled := session.needs.unsettled()):
            return False, ("T and S cannot both be defined yet. Every information need must first be probed and "
                           "given a reading (define_state with readings). Information needs still without a "
                           f"reading: {', '.join(map(str, unsettled))}.\n"
                           + session.needs.render())
        if T is not None:
            session.T, session.column_descriptions, session.column_sources = T, column_descriptions or {}, column_sources or {}
            session.t_version += 1
        if S is not None:
            session.S = S
        session.state_version += 1
        session.answer = None
        nxt = "call materialize (it builds the views of T if T changed, then runs S)" if session.S else "define S"
        return True, f"State defined (T: {', '.join(session.T) or 'none'}; S: {'set' if session.S else 'none'}). Next: {nxt}."

    def _check_T(self, session: Session, T: Any, descriptions: Any, sources: Any) -> str | None:
        if not isinstance(T, dict) or not T or not all(isinstance(c, list) and c for c in T.values()):
            return "T must map each view name to its list of columns."
        bad = [t for t in T if not _NAME.match(t) or t in session.datasets]
        if bad:
            return (f"Give the views of T new, simple names, using lowercase letters, digits and underscores. A view "
                    f"cannot have the name of a source table or of a dataset: {', '.join(bad)}.")
        if not isinstance(descriptions, dict):
            return "With T, also give column_descriptions: {view: {column: what it holds}}."
        if not isinstance(sources, dict):
            return "With T, also give column_sources: {view: {column: [\"<dataset>.<table>.<column>\", …]}}."
        missing = [f"{t}.{c}" for t, cols in T.items() for c in cols
                   if not isinstance((sources.get(t) or {}).get(c), list)]
        if missing:
            return f"column_sources must give a list for every column of T. Missing: {', '.join(missing)}."
        foreign = sorted({s.split(".", 1)[0] for cols in sources.values() for srcs in cols.values() for s in srcs
                          if s.split(".", 1)[0] not in session.datasets})
        if foreign:
            return f"column_sources names datasets this chat cannot use: {', '.join(foreign)}."
        return None

    def materialize(self, session: Session) -> Outcome:
        """Has the Materializer materialize the views of T (when T changed since it last did), then runs S over them."""
        with session.lock:
            if not session.T:
                return False, "Define T first, with define_state."
            filled = session.materialized()
            if not filled and self.materializer is None:
                return False, "The Materializer is not available on this server."
            if session.materializer_task is not None:
                return False, "The Materializer is already working for this chat."
            t_version = session.t_version
            task = {"T": session.T, "column_descriptions": session.column_descriptions,
                    "column_sources": session.column_sources}
        workspace = self._workspace(session)
        shown = ""
        if not filled:
            for dataset in sorted({s.split(".", 1)[0] for cols in task["column_sources"].values()
                                   for srcs in cols.values() for s in srcs}):
                workspace.attach(dataset)
            try:
                report = self.materializer(session, workspace, task)
            finally:
                for dataset in workspace.attached():  # Restores the sources' views the agent's code may have changed
                    workspace.attach(dataset, fresh=True)
            problems, tables = check_tables(workspace, task["T"])
            if problems:
                return False, f"T is not materialized: {'; '.join(problems)}.\nMaterializer's report: {report}"
            with session.lock:
                if session.t_version == t_version:
                    session.materialized_version = t_version
            shown = "\n\n".join(tables) + f"\n\nMaterializer's report: {report}\n\n"
        if not session.S:
            return True, shown + "T is materialized. Now define S (define_state), then call materialize again to run it."
        ok, result = self._execute(session)
        return ok, shown + result

    def _execute(self, session: Session) -> Outcome:
        """Runs S over the views of T; S's result is its variable `result`."""
        workspace = self._workspace(session)
        tables = {t: workspace.execute(f"SELECT * FROM {quote_ident(t)}") for t in session.T}
        run = run_python(workspace, session.S, {"tables": tables})
        if not run.ok:
            return False, "S failed: " + render(run)
        if run.frame is not None:
            workspace.save_frame(RESULT_TABLE, run.frame)
        shown = render(run)
        session.executed_version = session.state_version
        session.result_preview = shown
        return True, f"Result of S:\n{shown}\n\nNow give the answer from this result (answer)."

    def read_result(self, session: Session, output: int, offset: int = 0) -> Outcome:
        """Shows the page of a long reply (output) that starts at `offset`."""
        return pages.read_result(session, output, offset)

    def answer(self, session: Session, text: str) -> Outcome:
        """Gives the answer to the user, from the result of S."""
        if not session.executed():
            return False, "S has not run on the current T and S yet. Call materialize first; the answer must come from S's result."
        if not text.strip():
            return False, "The answer is empty."
        session.answer = text.strip()
        return True, "Answer recorded."

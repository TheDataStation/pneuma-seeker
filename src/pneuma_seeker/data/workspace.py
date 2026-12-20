import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import duckdb
from pandas import DataFrame

from pneuma_seeker.config import Config
from pneuma_seeker.data.catalog import Catalog
from pneuma_seeker.data.connectors import quote_ident


class Workspace:
    """Holds one chat's DuckDB connection, the datasets attached to it and its lock."""

    def __init__(self, path: Path, catalog: Catalog) -> None:
        self.path, self.catalog = path, catalog
        self.lock = threading.RLock()
        self._attached: dict[str, str] = {}  # Maps each dataset to the fingerprint it was attached at
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(path.as_posix())

    @contextmanager
    def held(self) -> Iterator["Workspace"]:
        """Holds the lock, so a run of statements is not interleaved with another's."""
        with self.lock:
            yield self

    def attach(self, dataset: str, fresh: bool = False) -> None:
        """
        Attaches a dataset under its name, again if its data changed since or with `fresh` (which undoes any
        change code made to its views). Raises DatasetUnavailable.
        """
        with self.lock:
            connector = self.catalog.connector(dataset)
            fingerprint = connector.fingerprint()
            attached = {row[0] for row in self._con.execute("SELECT database_name FROM duckdb_databases()").fetchall()}
            if dataset in attached:
                if self._attached.get(dataset) == fingerprint and not fresh:
                    return
                connector.detach(self._con, dataset)
            connector.attach(self._con, dataset)
            self._attached[dataset] = fingerprint

    def attached(self) -> list[str]:
        return sorted(self._attached)

    def execute(self, sql: str, params: tuple | list = ()) -> DataFrame:
        """Runs one statement and returns its result."""
        with self.lock:
            return self._con.execute(sql, params).fetchdf()

    def save_frame(self, name: str, frame: DataFrame) -> None:
        """Writes a DataFrame as the workspace table `name`, replacing any."""
        with self.lock:
            self._con.register("_seeker_frame", frame)
            try:
                self._con.execute(f"CREATE OR REPLACE TABLE {quote_ident(name)} AS SELECT * FROM _seeker_frame")
            finally:
                self._con.unregister("_seeker_frame")

    def drop(self, name: str) -> None:
        """Drops the workspace table or view `name`, whichever it is, if it exists."""
        with self.lock:
            kinds = self._con.execute(
                "SELECT table_type FROM information_schema.tables "
                "WHERE table_name = ? AND table_catalog = current_database()", [name],
            ).fetchall()
            for (kind,) in kinds:
                self._con.execute(f"DROP {'VIEW' if kind == 'VIEW' else 'TABLE'} IF EXISTS {quote_ident(name)}")

    def reopen(self) -> list[str]:
        """Replaces the connection after DuckDB refused it, attaching its datasets again; returns their names."""
        with self.lock:
            try:
                self._con.close()
            except Exception:
                pass
            self._con = duckdb.connect(self.path.as_posix())
            datasets, self._attached = list(self._attached), {}
            for dataset in datasets:
                self.attach(dataset)
            return datasets

    def close(self) -> None:
        with self.lock:
            try:
                self._con.close()
            except Exception:
                pass


class Workspaces:
    """Keeps the open workspaces, one per chat."""

    def __init__(self, config: Config, catalog: Catalog) -> None:
        self.config, self.catalog = config, catalog
        self._open: dict[str, Workspace] = {}
        self._lock = threading.Lock()

    def get(self, chat_id: str) -> Workspace:
        """Returns the chat's workspace, opening it on first use."""
        with self._lock:
            if chat_id not in self._open:
                path = self.config.workspace_root / f"{chat_id}.duckdb"
                self._open[chat_id] = Workspace(path, self.catalog)
            return self._open[chat_id]

    def close(self, chat_id: str, delete: bool = False) -> None:
        """Closes the chat's workspace, deleting its file with `delete`."""
        with self._lock:
            workspace = self._open.pop(chat_id, None)
        if workspace is not None:
            workspace.close()
        if delete:
            path = self.config.workspace_root / f"{chat_id}.duckdb"
            for file in (path, path.with_suffix(".duckdb.wal")):
                file.unlink(missing_ok=True)

    def close_all(self) -> None:
        for chat_id in list(self._open):
            self.close(chat_id)

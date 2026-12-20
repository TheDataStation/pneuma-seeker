import json
import os
import re
import threading
from pathlib import Path

from pneuma_seeker.config import Config
from pneuma_seeker.data.connectors import DatasetConnector, build

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
NAME_RULE = "lowercase letters, digits and underscores, starting with a letter, at most 63 characters"


def _write(path: Path, data: dict) -> None:
    """Writes JSON so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    os.replace(staging, path)


class Catalog:
    """Keeps the registered datasets, their connectors and their descriptions."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.path = config.STATE_ROOT / "datasets.json"
        self._lock = threading.Lock()

    def sources(self) -> dict[str, dict]:
        """Returns {name: {"type", "config"}} of every registered dataset."""
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}

    def names(self) -> list[str]:
        return sorted(self.sources())

    def get(self, name: str) -> dict | None:
        return self.sources().get(name)

    def register(self, name: str, connector_type: str, config: dict) -> bool:
        """
        Registers a dataset, in place of any of the same name; returns False if it was already registered
        the same way. Raises ValueError for an invalid name, connector type or config.
        """
        if not NAME_RE.match(name):
            raise ValueError(f"Invalid dataset name {name!r}: use {NAME_RULE}.")
        stored = build(connector_type, config).stored_config()
        with self._lock:
            sources = self.sources()
            if sources.get(name) == {"type": connector_type, "config": stored}:
                return False
            sources[name] = {"type": connector_type, "config": stored}
            _write(self.path, sources)
        return True

    def remove(self, name: str) -> None:
        """Unregisters a dataset and drops its descriptions (its data is left alone)."""
        with self._lock:
            sources = self.sources()
            if sources.pop(name, None) is not None:
                _write(self.path, sources)
        self._descriptions_path(name).unlink(missing_ok=True)

    def connector(self, name: str) -> DatasetConnector:
        """Returns the dataset's connector. Raises KeyError for an unknown dataset."""
        source = self.get(name)
        if source is None:
            raise KeyError(f"No dataset named {name!r}.")
        return build(source["type"], source["config"])

    def fingerprint(self, name: str) -> str:
        """Returns a value that changes when the dataset's data may have."""
        return self.connector(name).fingerprint()

    def table_names(self, name: str) -> list[str]:
        """Returns the dataset's (cleaned) table names."""
        return self.connector(name).table_names()


    def _descriptions_path(self, name: str) -> Path:
        return self.config.STATE_ROOT / "descriptions" / f"{name}.json"

    def descriptions(self, name: str) -> dict:
        """Returns the dataset's {"dataset", "tables", "columns"} descriptions (empty ones if it has none)."""
        try:
            stored = json.loads(self._descriptions_path(name).read_text())
        except FileNotFoundError:
            stored = {}
        return {"dataset": stored.get("dataset", ""), "tables": stored.get("tables", {}),
                "columns": stored.get("columns", {})}

    def set_descriptions(self, name: str, descriptions: dict) -> None:
        """Replaces the dataset's descriptions."""
        _write(self._descriptions_path(name), {"dataset": descriptions.get("dataset", ""),
                                               "tables": descriptions.get("tables", {}),
                                               "columns": descriptions.get("columns", {})})

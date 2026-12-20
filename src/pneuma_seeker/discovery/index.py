import fcntl
import hashlib
import json
import logging
import math
import os
import re
import shutil
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import duckdb
import numpy as np

from pneuma_seeker.config import Config
from pneuma_seeker.data.catalog import Catalog
from pneuma_seeker.data.connectors import quote_ident
from pneuma_seeker.discovery.descriptions import TableDescriptions
from pneuma_seeker.discovery.m1 import M1, TABLE_INSTRUCTIONS, seeded_rng
from pneuma_seeker.llm import LLM, Counted, Usage

SAMPLE_ROWS = 5
_MAX_VALUE_CHARS = 40
_K1, _B = 1.5, 0.75
_INDEX_VERSION = "seeker-r1-v1"  # Changes with the index format, which rebuilds every index

_log = logging.getLogger("pneuma_seeker.discovery")

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def cell(value: Any) -> str:
    text = "" if value is None else str(value).replace("\n", " ")
    return text if len(text) <= _MAX_VALUE_CHARS else text[: _MAX_VALUE_CHARS - 1] + "…"


def table_text(table: dict, max_columns: int, header: bool = True, generated: dict | None = None) -> str:
    """
    Returns the R1 text retrieval reads for a table: its description and its columns with theirs, a
    registered one winning over a generated one (`generated`: {"table": text, "columns": {column: text}}).
    """
    columns = table["columns"][:max_columns]
    more = len(table["columns"]) - len(columns)
    lines = [f"Table: {table['name']} (dataset {table['dataset_name']})"] if header else []
    generated = generated or {}
    generated_columns = generated.get("columns", {})
    if description := table.get("description") or generated.get("table"):
        lines.append(f"Description: {description}")
    lines.append("Columns:")
    for c in columns:
        described = c.get("description") or generated_columns.get(c["name"], "")
        lines.append(f"- {c['name']}: {described}" if described else f"- {c['name']}")
    if more:
        lines.append(f"- … and {more} more columns")
    return "\n".join(lines)


def schema_key(columns: list[dict]) -> str:
    return hashlib.sha256("|".join(f"{c['name']}:{c.get('type', '')}" for c in columns).encode()).hexdigest()


def families(tables: list[dict]) -> dict[str, list[dict]]:
    """Returns the tables grouped by identical columns, in table order."""
    groups: dict[str, list[dict]] = {}
    for table in tables:
        groups.setdefault(schema_key(table["columns"]), []).append(table)
    return groups


def build_candidates(dataset_name: str, tables: list[dict], max_columns: int, max_names: int,
                     generated: dict[str, dict] | None = None) -> list[dict]:
    """Builds one candidate per table, or per family of tables with identical columns."""
    generated = generated or {}
    out = []
    for key, members in families(tables).items():
        first = members[0]
        own = next((generated[t["name"]] for t in members if t["name"] in generated), None)
        if len(members) == 1:
            out.append({"id": f"{dataset_name}.{first['name']}",
                        "content": table_text(first, max_columns, generated=own),
                        "tables": [first["name"]]})
            continue
        names = [t["name"] for t in members]
        shown = ", ".join(names[:max_names]) + (f", … and {len(names) - max_names} more" if len(names) > max_names else "")
        content = (f"Family of {len(names)} tables with the same columns (dataset {dataset_name}): {shown}\n"
                   + table_text(first, max_columns, header=False, generated=own))
        out.append({"id": f"{dataset_name}:family:{key[:16]}", "content": content, "tables": names})
    return out


class TermIndex:
    """Scores tables with Agentic Catalog's BM25, saved as an inverted index."""

    def __init__(self, vocabulary: dict[str, int], pointers, documents, frequencies, lengths) -> None:
        self._vocabulary = vocabulary
        self._pointers = pointers  # Stores term t's postings at [pointers[t], pointers[t + 1])
        self._documents = documents
        self._frequencies = frequencies
        self._lengths = lengths
        self._size = len(lengths)
        self._average = sum(int(n) for n in lengths) / self._size if self._size else 0.0

    @classmethod
    def build(cls, texts: list[str]) -> "TermIndex":
        tokenized = [tokenize(t) for t in texts]
        postings: dict[str, list[tuple[int, int]]] = {}
        for doc, tokens in enumerate(tokenized):
            for term, count in Counter(tokens).items():
                postings.setdefault(term, []).append((doc, count))
        vocabulary = {term: i for i, term in enumerate(postings)}
        pointers = np.zeros(len(vocabulary) + 1, dtype=np.int64)
        documents, frequencies = [], []
        for term, i in vocabulary.items():
            for doc, count in postings[term]:
                documents.append(doc)
                frequencies.append(count)
            pointers[i + 1] = len(documents)
        return cls(vocabulary, pointers, np.asarray(documents, dtype=np.int64),
                   np.asarray(frequencies, dtype=np.int64), np.asarray([len(t) for t in tokenized], dtype=np.int64))

    def save(self, directory: Path) -> None:
        (directory / "vocabulary.json").write_text(json.dumps(self._vocabulary))
        np.savez(directory / "postings.npz", pointers=self._pointers, documents=self._documents,
                 frequencies=self._frequencies, lengths=self._lengths)

    @classmethod
    def load(cls, directory: Path) -> "TermIndex":
        arrays = np.load(directory / "postings.npz")
        return cls(json.loads((directory / "vocabulary.json").read_text()), arrays["pointers"],
                   arrays["documents"], arrays["frequencies"], arrays["lengths"])

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self._size, dtype=np.float64)
        n = self._size
        for term in tokenize(query):
            t = self._vocabulary.get(term)
            if t is None:
                continue
            lo, hi = int(self._pointers[t]), int(self._pointers[t + 1])
            docs, tf = self._documents[lo:hi], self._frequencies[lo:hi].astype(np.float64)
            df = hi - lo
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            out[docs] += idf * tf * (_K1 + 1) / (tf + _K1 * (1 - _B + _B * self._lengths[docs] / self._average))
        return out


_process_lock = threading.Lock()
_dataset_locks: dict[str, threading.Lock] = {}
_cache: dict[str, tuple[str, dict, list[dict], TermIndex]] = {}


def _dataset_lock(key: str) -> threading.Lock:
    with _process_lock:
        return _dataset_locks.setdefault(key, threading.Lock())


class DiscoveryIndex:
    """Stores each dataset's index in versions; CURRENT points at the current one."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root) / "discovery"

    def get(self, dataset_name: str, fingerprint: str, scan) -> tuple[list[dict], TermIndex]:
        """Returns the dataset's candidates and BM25, (re)built with `scan()` if missing or stale."""
        directory = self.root / dataset_name
        loaded = self._load(directory)
        if loaded is None or loaded[1].get("fingerprint") != fingerprint:
            with _dataset_lock(str(directory)):
                loaded = self._load(directory)
                if loaded is None or loaded[1].get("fingerprint") != fingerprint:
                    self._build(directory, dataset_name, fingerprint, scan)
                    loaded = self._load(directory)
        assert loaded is not None
        return loaded[2], loaded[3]

    def rebuild(self, dataset_name: str, fingerprint: str, scan) -> int:
        """Rebuilds the dataset's index even if it looks current; returns its candidate count."""
        directory = self.root / dataset_name
        with _dataset_lock(str(directory)):
            self._build(directory, dataset_name, fingerprint, scan, force=True)
            loaded = self._load(directory)
        assert loaded is not None
        return len(loaded[2])

    def status(self, dataset_name: str) -> dict | None:
        """Returns the current index's metadata (fingerprint, built_at, candidates), or None if never built."""
        loaded = self._load(self.root / dataset_name)
        return loaded[1] if loaded else None

    def _load(self, directory: Path):
        try:
            version = (directory / "CURRENT").read_text().strip()
        except FileNotFoundError:
            return None
        key = str(directory)
        cached = _cache.get(key)
        if cached and cached[0] == version:
            return cached
        path = directory / version
        try:
            meta = json.loads((path / "meta.json").read_text())
            candidates = json.loads((path / "candidates.json").read_text())
            index = TermIndex.load(path)
        except (FileNotFoundError, ValueError):
            return None
        _cache[key] = (version, meta, candidates, index)
        return _cache[key]

    def _build(self, directory: Path, dataset_name: str, fingerprint: str, scan, force: bool = False) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = self._load(directory)
            if current and current[1].get("fingerprint") == fingerprint and not force:
                return
            candidates = scan()
            version = uuid.uuid4().hex
            staging = directory / f".staging-{version}"
            staging.mkdir()
            TermIndex.build([c["content"] for c in candidates]).save(staging)
            (staging / "candidates.json").write_text(json.dumps(candidates))
            (staging / "meta.json").write_text(json.dumps({
                "fingerprint": fingerprint,
                "candidates": len(candidates),
                "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }))
            os.replace(staging, directory / version)
            pointer = directory / f".CURRENT-{version}"
            pointer.write_text(version)
            os.replace(pointer, directory / "CURRENT")
            keep = {version, current[0] if current else None}
            for path in directory.iterdir():
                if path.is_dir() and path.name not in keep:
                    shutil.rmtree(path, ignore_errors=True)
            _log.info(f"built the discovery index of {dataset_name}: {len(candidates)} candidates")


def read_tables(catalog: Catalog, dataset_name: str, progress: Callable[[int, int], None] | None = None) -> list[dict]:
    """
    Returns each table of a dataset with its columns (name, type, registered description), its registered
    description and its first SAMPLE_ROWS rows, read on a connection of its own.
    """
    connector = catalog.connector(dataset_name)
    descriptions = catalog.descriptions(dataset_name)
    con = duckdb.connect()
    try:
        connector.attach(con, dataset_name)
        names = [row[0] for row in con.execute(
            "SELECT view_name FROM duckdb_views() WHERE database_name = ? AND NOT internal ORDER BY 1",
            [dataset_name]).fetchall()]
        tables = []
        for done, name in enumerate(names):
            if progress:
                progress(done, len(names))
            relation = f"{quote_ident(dataset_name)}.{quote_ident(name)}"
            types = con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()
            rows = con.execute(f"SELECT * FROM {relation} LIMIT {SAMPLE_ROWS}").fetchdf()
            column_descriptions = descriptions["columns"].get(name, {})
            tables.append({
                "name": name,
                "dataset_name": dataset_name,
                "description": descriptions["tables"].get(name, ""),
                "columns": [{"name": c, "type": t, "description": column_descriptions.get(c, "")}
                            for c, t, *_ in types],
                "sample_rows": rows.astype(object).where(rows.notna(), None).values.tolist(),
            })
        if progress:
            progress(len(names), len(names))
        return tables
    finally:
        con.close()


class Discovery:
    """Finds the tables of a dataset that an information need could require."""

    def __init__(self, config: Config, catalog: Catalog, llm: LLM | None) -> None:
        self.config, self.catalog = config, catalog
        self.index = DiscoveryIndex(config.index_root)
        self.llm = llm
        self.descriptions = TableDescriptions(config, llm, _log)

    def discover(self, query: str, dataset_name: str, k: int = 10, seed: str = "", usage: Usage | None = None) -> dict:
        """Returns the dataset's tables relevant to the query, best first; M1's tokens are counted in `usage`."""
        candidates, index = self._index(dataset_name)
        if not candidates:
            return {"tables": [], "read": 0, "of": 0, "fallback": False}
        scores = index.scores(query)
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))

        def ranked():
            for i in order:
                yield {**candidates[i], "score": float(scores[i])}

        if self.llm is None:
            self.llm = LLM(self.config)
        llm = Counted(self.llm, usage) if usage is not None and isinstance(self.llm, LLM) else self.llm
        result = M1(llm, _log).select(
            query, ranked(), seeded_rng(seed, query, dataset_name),
            tau=self.config.TABLE_DISCOVERY_BATCH_TOKENS,
            window_batches=self.config.M1_WINDOW_BATCHES,
            empty_windows=self.config.M1_EMPTY_WINDOWS,
            budget=self.config.M1_TOKEN_BUDGET,
            instructions=TABLE_INSTRUCTIONS,
        )
        accepted = result.accepted
        if result.failed:
            _log.warning(f"M1 failed ({result.errors[0]}): using the BM25 top {k}")
            accepted = [c for _, c in zip(range(k), ranked())]
        names = [name for c in accepted for name in c["tables"]]
        return {"tables": self.describe(dataset_name, names), "read": result.read, "of": len(candidates),
                "fallback": result.failed}

    def describe(self, dataset_name: str, names: list[str]) -> list[dict]:
        """Returns tables of a dataset as {"dataset", "table", "description", "columns"}, from its index."""
        tables = {t["name"]: t for t in self._tables(dataset_name)}
        return [{"dataset": dataset_name, "table": name, "description": tables[name]["description"],
                 "columns": [{k: c[k] for k in ("name", "type", "description")} for c in tables[name]["columns"]]}
                for name in names if name in tables]

    def rebuild(self, dataset_name: str, progress: Callable[[int, int], None] | None = None) -> int:
        """Rebuilds the dataset's index now; returns its candidate count."""
        return self.index.rebuild(dataset_name, self._fingerprint(dataset_name),
                                  lambda: self._scan(dataset_name, progress))

    def status(self, dataset_name: str) -> str:
        """Returns "current", "stale" or "missing"."""
        meta = self.index.status(dataset_name)
        if meta is None:
            return "missing"
        return "current" if meta.get("fingerprint") == self._fingerprint(dataset_name) else "stale"

    def _index(self, dataset_name: str) -> tuple[list[dict], TermIndex]:
        return self.index.get(dataset_name, self._fingerprint(dataset_name), lambda: self._scan(dataset_name))

    def _tables(self, dataset_name: str) -> list[dict]:
        self._index(dataset_name)  # Builds the index if missing or stale, storing the tables read
        path = self.index.root / dataset_name / "tables.json"
        return json.loads(path.read_text())

    def _fingerprint(self, dataset_name: str) -> str:
        path = self.config.DESCRIPTIONS_FILE
        seed = f"{Path(path).name}:{os.path.getsize(path)}" if path and os.path.exists(path) else ""
        descriptions = hashlib.sha256(json.dumps(self.catalog.descriptions(dataset_name), sort_keys=True)
                                      .encode()).hexdigest()[:16]
        return "|".join([_INDEX_VERSION, self.catalog.fingerprint(dataset_name), descriptions, seed,
                         str(self.config.TABLE_DISCOVERY_MAX_COLUMNS), str(self.config.TABLE_DISCOVERY_GROUP_MAX_NAMES)])

    def _scan(self, dataset_name: str, progress: Callable[[int, int], None] | None = None) -> list[dict]:
        tables = read_tables(self.catalog, dataset_name, progress)
        groups = list(families(tables).values())  # Lets each family's first table stand for it
        generated = self.descriptions.fill(
            dataset_name, [g[0] for g in groups], schema_key, cell,
            members={g[0]["name"]: [t["name"] for t in g[1:]] for g in groups},
        )
        directory = self.index.root / dataset_name
        directory.mkdir(parents=True, exist_ok=True)
        staging = directory / "tables.json.tmp"
        staging.write_text(json.dumps([{k: v for k, v in t.items() if k != "sample_rows"} for t in tables],
                                      ensure_ascii=False))
        os.replace(staging, directory / "tables.json")
        return build_candidates(dataset_name, tables, self.config.TABLE_DISCOVERY_MAX_COLUMNS,
                                self.config.TABLE_DISCOVERY_GROUP_MAX_NAMES, generated)

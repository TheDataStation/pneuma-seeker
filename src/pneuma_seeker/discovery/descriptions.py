import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from pneuma_seeker.config import Config
from pneuma_seeker.llm import LLM
from pneuma_seeker.text import clean_column_table_name, parse_json

CONCURRENCY = 8  # Describes this many tables at once
UNREADABLE_RETRIES = 3

# Uses Agentic Catalog's instructions, verbatim.
INSTRUCTIONS = (
    "You write descriptions for a table in an organization's data catalog. They are used to find the table that can "
    "answer a question, so describe what the data records, not how it could be used. You get the table's name, its "
    "dataset, its columns with their types, the descriptions that already exist, and sample rows. Write only the "
    "descriptions that are asked for: for the table, one or two sentences on what each row represents and what the "
    "table covers; for each column, one short sentence on what it records, including its unit, format or the meaning "
    "of its codes where the name and samples make it clear. State only what the name, the types, the existing "
    "descriptions and the samples support; do not guess beyond them. Output only the JSON object.")


def missing(table: dict, max_columns: int) -> tuple[bool, list[str]]:
    """Returns (whether the table lacks a description, the first max_columns columns that lack one)."""
    columns = table["columns"][:max_columns]
    return (not (table.get("description") or "").strip(),
            [c["name"] for c in columns if not (c.get("description") or "").strip()])


def prompt(table: dict, max_columns: int, need_table: bool, need_columns: list[str], cell: Callable) -> str:
    """Returns Agentic Catalog's request for a table's missing descriptions, with the JSON shape it asks for."""
    columns = table["columns"][:max_columns]
    lines = [f"Table: {table['name']} (dataset {table['dataset_name']})"]
    if table.get("description"):
        lines.append(f"Table description: {table['description']}")
    lines.append("Columns:")
    for c in columns:
        lines.append(f"- {c['name']} ({c.get('type') or 'unknown type'})"
                     + (f": {c['description']}" if c.get("description") else ""))
    lines.append("Sample rows (" + " | ".join(c["name"] for c in columns) + "):")
    lines += [" | ".join(cell(v) for v in row[: len(columns)]) for row in table.get("sample_rows", [])]
    asked = (["the table description"] if need_table else []) + (
        [f"the columns {', '.join(need_columns)}"] if need_columns else [])
    shape = {**({"table_description": "..."} if need_table else {}),
             **({"columns": {name: "..." for name in need_columns}} if need_columns else {})}
    lines.append("\nWrite " + " and ".join(asked) + f", as this JSON object: {json.dumps(shape)}")
    return "\n".join(lines)


def from_file(path: str, dataset_name: str) -> dict[str, dict]:
    """
    Returns {table: {"table": text, "columns": {column: text}}} of the file's generated descriptions,
    with table and column names normalized as registered tables' are (clean_column_table_name).
    """
    if not path or not os.path.exists(path):
        return {}
    out = {}
    with open(path) as f:
        for row in map(json.loads, f):
            if row.get("dataset") != dataset_name:
                continue
            td = row.get("table_description") or {}
            out[clean_column_table_name(row["table"])] = {
                "table": td.get("text", "") if td.get("source") == "llm" else "",
                "columns": {clean_column_table_name(c["name"]): c["description"]
                            for c in row.get("columns", []) if c.get("source") == "llm"},
            }
    return out


class TableDescriptions:
    """Keeps the generated descriptions of a dataset's tables."""

    def __init__(self, config: Config, llm: LLM | None, logger: Any) -> None:
        self.config = config
        self.llm = llm
        self.logger = logger
        self.root = config.index_root / "table_descriptions"

    def _path(self, dataset_name: str) -> Path:
        return self.root / f"{dataset_name}.json"

    def stored(self, dataset_name: str) -> dict[str, dict]:
        try:
            return json.loads(self._path(dataset_name).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def fill(self, dataset_name: str, tables: list[dict], schema_key: Callable, cell: Callable,
             members: dict[str, list[str]] | None = None) -> dict[str, dict]:
        """Returns {table: {"table": text, "columns": {column: text}}}: stored, else from the file, else generated."""
        members = members or {}
        max_columns = self.config.TABLE_DISCOVERY_MAX_COLUMNS
        have = self.stored(dataset_name)
        seeded = from_file(self.config.DESCRIPTIONS_FILE, dataset_name)
        out: dict[str, dict] = {}
        todo = []
        for table in tables:
            key = schema_key(table["columns"])
            need_table, need_columns = missing(table, max_columns)
            if not (need_table or need_columns):
                continue
            if have.get(table["name"], {}).get("schema_key") == key:
                out[table["name"]] = have[table["name"]]
            elif named := next((clean_column_table_name(m) for m in [table["name"], *members.get(table["name"], [])]
                                if clean_column_table_name(m) in seeded), None):
                entry = seeded[named]
                columns = {c["name"]: entry["columns"][clean_column_table_name(c["name"])]
                           for c in table["columns"] if clean_column_table_name(c["name"]) in entry["columns"]}
                out[table["name"]] = {"table": entry["table"], "columns": columns, "schema_key": key, "source": "file"}
            else:
                todo.append((table, key, need_table, need_columns))
        if todo:
            self.logger.info(f"[TableDescriptions] {dataset_name}: generating descriptions for {len(todo)} table(s)")

            def one(item):
                table, key, need_table, need_columns = item
                generated = self._generate(table, need_table, need_columns, cell)
                return table["name"], generated and {**generated, "schema_key": key, "source": "generated"}

            with ThreadPoolExecutor(CONCURRENCY) as pool:
                # Skips a table whose descriptions failed; the next build tries again.
                out.update({name: entry for name, entry in pool.map(one, todo) if entry})
        if out != {k: v for k, v in have.items() if k in out}:
            self.root.mkdir(parents=True, exist_ok=True)
            staging = self._path(dataset_name).with_suffix(".json.tmp")
            staging.write_text(json.dumps({**have, **out}, indent=1, ensure_ascii=False))
            os.replace(staging, self._path(dataset_name))
        return out

    def _llm(self) -> LLM:
        if self.llm is None:  # Creates the model only when a description is needed
            self.llm = LLM(self.config)
        return self.llm

    def _generate(self, table: dict, need_table: bool, need_columns: list[str], cell: Callable) -> dict | None:
        """
        Returns the table's generated descriptions, or None if no readable reply came; a reply that is
        not the asked-for JSON is asked for again.
        """
        request = prompt(table, self.config.TABLE_DISCOVERY_MAX_COLUMNS, need_table, need_columns, cell)
        reply: Any = None
        for _ in range(UNREADABLE_RETRIES):
            try:
                raw = self._llm().chat(INSTRUCTIONS, request, json_mode=True,
                                       effort=self.config.TABLE_DESCRIPTION_EFFORT)
                reply = parse_json(raw)
                break
            except Exception as exc:  # Retries once, then goes without
                self.logger.warning(f"[TableDescriptions] {table['dataset_name']}.{table['name']}: {exc}")
        if not isinstance(reply, dict):
            return None
        columns = reply.get("columns") if isinstance(reply.get("columns"), dict) else {}
        return {"table": str(reply.get("table_description", "")) if need_table else "",
                "columns": {c: str(columns.get(c, "")) for c in need_columns}}

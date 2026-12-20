import argparse
import json
import logging
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pandas import DataFrame
from tqdm import tqdm

import duckdb

from pneuma_seeker.config import Config
from pneuma_seeker.data.catalog import Catalog

BUILD_MEMORY_LIMIT = "2GB"  # Caps DuckDB's memory while building; the rest spills to disk


def _quote(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def describe(run: Callable[[str], DataFrame], relation: str) -> dict[str, str]:
    """Returns {column: type} of a table."""
    described = run(f"DESCRIBE SELECT * FROM {relation}")
    return {str(r["column_name"]): str(r["column_type"]) for _, r in described.iterrows()}

VERSION = "dp-v1"  # Changes with the detection rules, which rebuilds every dataset's pitfalls

# Profiles tables as Agentic Catalog does.
SAMPLE_ROWS = 100_000  # Samples larger tables down to this many rows
SCAN_CHARS = 1000  # Reads text up to this many characters
VALUE_CHARS = 200  # Clips a value kept as evidence to this length
TOP = 8
SHORT_TEXT = 40  # Keeps a text column's shapes only for short values
SHAPES = 8
FAIL_EXAMPLES = 5
_NUMERIC = ("INT", "DOUBLE", "DECIMAL", "FLOAT", "REAL", "NUMERIC", "HUGEINT")
_TEMPORAL = ("DATE", "TIME")
_SAMPLE = "_pitfall_sample"

# Detects pitfalls with Agentic Catalog's rules.
MAX_UNPARSED_SHARE = 0.10
MIN_SHAPE_SHARE = 0.05
MIN_TOP_SHAPES_SHARE = 0.80
STATUS_MAX_VALUES = 10
STATUS_MINORITY = (0.005, 0.30)
STATUS_NAME_WORDS = {"exclude", "excluded", "exclusion", "filter", "filtered", "flag", "flagged", "valid", "validity",
                     "invalid", "qc", "quality", "deleted", "removed", "duplicate", "dup", "retracted", "suppressed",
                     "outlier", "include", "included", "inclusion"}
STATUS_VALUES = {"pass", "fail", "failed", "excluded", "exclude", "invalid", "removed", "duplicate", "suppressed",
                 "flagged", "outlier", "retracted"}
VARIANT_MAX_DISTINCT = 20_000
VARIANT_MAX_MEAN_CHARS = 80
EXAMPLES = 3
SENTINEL_MIN_SHARE = 0.01
SENTINEL_RATIO = 5
SENTINEL_MIN_DISTINCT = 20
NATURAL_BOUNDS = {0, 1, 100}
NEAR = 20
_TWIN_SUFFIX = re.compile(r"(\.\d|_\d|\s\(\d\))$")
_WORDS = re.compile(r"[a-z]+")

_cache: dict[str, tuple[float, dict]] = {}


def _value(v) -> str | None:
    if v is None or v != v:
        return None
    text = str(v)
    return text if len(text) <= VALUE_CHARS else text[:VALUE_CHARS] + "…"


def _scalar(df: DataFrame):
    value = df.iloc[0, 0]
    return None if value != value else value


def _column(run: Callable[[str], DataFrame], rel: str, name: str, kind: str, rows: int) -> dict:
    """Returns one column's profile: type, nulls, approximate distinct count, top values, and by type more."""
    col = _quote(name)
    got = run(f"SELECT count(*) - count({col}) AS nulls, approx_count_distinct({col}) AS d FROM {rel}").iloc[0]
    nulls, distinct = int(got["nulls"]), int(got["d"] or 0)
    top = run(f"SELECT CAST({col} AS VARCHAR) AS v, count(*) AS n FROM {rel} GROUP BY 1 ORDER BY n DESC, 1 NULLS LAST "
              f"LIMIT {TOP}")
    p = {"name": name, "type": kind, "nulls": nulls, "distinct": distinct,
         "top": [{"value": _value(v), "count": int(n)} for v, n in zip(top["v"], top["n"])]}
    upper = kind.upper()
    if any(k in upper for k in _NUMERIC + _TEMPORAL):
        lo_hi = run(f"SELECT min({col}) AS lo, max({col}) AS hi FROM {rel}").iloc[0]
        p["min"], p["max"] = lo_hi["lo"], lo_hi["hi"]
    elif "VARCHAR" in upper and rows - nulls > 0:
        nonnull = rows - nulls
        mean_len = _scalar(run(f"SELECT avg(length({col})) FROM {rel}")) or 0
        if mean_len <= SHORT_TEXT:
            shape = f"regexp_replace({col}, '[0-9]', '9', 'g')"
            shapes = run(f"SELECT {shape} AS s, count(*) AS n FROM {rel} WHERE {col} IS NOT NULL "
                         f"GROUP BY 1 ORDER BY n DESC, 1 LIMIT {SHAPES + 1}")
            if len(shapes) > 1 and (len(shapes) <= SHAPES or distinct > 2 * SHAPES):
                p["shapes"] = [{"shape": _value(s), "count": int(n)} for s, n in zip(shapes["s"][:SHAPES], shapes["n"][:SHAPES])]
        for target, cast in (("number", f"TRY_CAST(replace({col}, ',', '') AS DOUBLE)"),
                             ("date", f"TRY_CAST({col} AS TIMESTAMP)")):
            ok = int(_scalar(run(f"SELECT count({cast}) FROM {rel}")) or 0)
            if ok >= 0.5 * nonnull and ok < nonnull:
                bad = run(f"SELECT DISTINCT {col} AS v FROM {rel} WHERE {col} IS NOT NULL AND {cast} IS NULL "
                          f"LIMIT {FAIL_EXAMPLES}")
                p[f"not_a_{target}"] = {"count": nonnull - ok, "examples": [_value(v) for v in bad["v"]]}
    return p


def _words(name: str) -> set[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return set(_WORDS.findall(spaced.lower()))


def _nonnull(column: dict, rows: int) -> int:
    return max(rows - (column.get("nulls") or 0), 0)


def _collapse(shape: str) -> str:
    return re.sub(r"9(,9)+", "9", re.sub(r"9+", "9", shape))


def from_profile(profile: dict) -> list[dict]:
    """Returns the pitfalls a table's profile shows: not_a_number/date, mixed_formats, status_column, twin_columns."""
    rows = profile.get("sampled_rows") or profile.get("rows") or 0
    out = []
    for c in profile.get("columns", []):
        nonnull = _nonnull(c, rows)
        if not nonnull:
            continue
        for target in ("number", "date"):
            bad = c.get(f"not_a_{target}")
            if bad and 0 < bad["count"] <= MAX_UNPARSED_SHARE * nonnull:
                out.append({"column": c["name"], "kind": f"not_a_{target}",
                            "evidence": {"count": bad["count"], "of": nonnull, "examples": bad["examples"][:EXAMPLES]}})
        if c.get("shapes"):
            merged: dict[str, int] = defaultdict(int)
            for s in c["shapes"]:
                if "9" in (s["shape"] or ""):  # Skips shapes without digits, which are categories, not formats
                    merged[_collapse(s["shape"])] += s["count"]
            total = max(sum(merged.values()), nonnull)
            frequent = sorted(((n, s) for s, n in merged.items() if n >= MIN_SHAPE_SHARE * total), reverse=True)
            if len(frequent) >= 2 and frequent[0][0] + frequent[1][0] >= MIN_TOP_SHAPES_SHARE * total:
                out.append({"column": c["name"], "kind": "mixed_formats",
                            "evidence": {"shapes": [{"shape": s, "count": n} for n, s in frequent[:EXAMPLES]]}})
        top = c.get("top") or []
        distinct = c.get("distinct") or 0
        if 2 <= distinct <= STATUS_MAX_VALUES and top:
            minority = 1 - top[0]["count"] / nonnull
            values = {str(t["value"]).strip().lower() for t in top if t["value"] is not None}
            named = bool(_words(c["name"]) & STATUS_NAME_WORDS)
            if STATUS_MINORITY[0] <= minority <= STATUS_MINORITY[1] and (named or values & STATUS_VALUES):
                out.append({"column": c["name"], "kind": "status_column",
                            "evidence": {"values": [{"value": t["value"], "count": t["count"]} for t in top[:5]],
                                         "minority_share": round(minority, 3)}})
    groups: dict[str, list[str]] = defaultdict(list)
    for c in profile.get("columns", []):
        groups[_TWIN_SUFFIX.sub("", c["name"])].append(c["name"])
    for names in groups.values():
        if len(names) > 1:
            out.append({"column": names[0], "kind": "twin_columns", "evidence": {"columns": names}})
    return out


def _normalized(value: str) -> str | None:
    if not re.search(r"[a-zA-Z]", value):
        return None
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", value.lower())).strip() or None


def _prefix(value: str) -> str | None:
    for sep in (":", "@"):
        if sep in value:
            head, tail = (part.strip() for part in value.split(sep, 1))
            if " " in head and re.search(r"[a-zA-Z]{2}", head) and tail:
                return head.lower()
            return None
    return None


def _variant_groups(values: list[tuple[str, int]], key) -> list[list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for v, _ in values:
        k = key(v)
        if k:
            groups[k].append(v)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def from_sample(run: Callable[[str], DataFrame], rel: str, profile: dict) -> list[dict]:
    """Returns the pitfalls that need the values themselves: spelling_variants, shared_prefix, sentinel_value."""
    rows = profile.get("sampled_rows") or profile.get("rows") or 0
    out = []
    for c in profile.get("columns", []):
        col, kind, distinct = _quote(c["name"]), (c.get("type") or "").upper(), c.get("distinct") or 0
        nonnull = _nonnull(c, rows)
        if not nonnull:
            continue
        if "VARCHAR" in kind and 2 <= distinct <= VARIANT_MAX_DISTINCT:
            mean = _scalar(run(f"SELECT avg(length({col})) FROM {rel}")) or 0
            if mean > VARIANT_MAX_MEAN_CHARS:
                continue
            got = run(f"SELECT {col} AS v, count(*) AS n FROM {rel} WHERE {col} IS NOT NULL GROUP BY 1")
            values = [(str(v), int(n)) for v, n in zip(got["v"], got["n"])]
            for name, key in (("spelling_variants", _normalized), ("shared_prefix", _prefix)):
                found = _variant_groups(values, key)
                if name == "shared_prefix":
                    found = [g for g in found if len(set(g)) > 1]
                if found:
                    out.append({"column": c["name"], "kind": name,
                                "evidence": {"groups": len(found), "examples": found[:EXAMPLES]}})
        elif any(k in kind for k in _NUMERIC) and distinct >= SENTINEL_MIN_DISTINCT:
            for edge in ("min", "max"):
                v = _scalar(run(f"SELECT {edge}({col}) FROM {rel}"))
                if v is None or v in NATURAL_BOUNDS:
                    continue
                near = run(f"SELECT {col} AS x, count(*) AS n FROM {rel} WHERE {col} IS NOT NULL GROUP BY 1 "
                           f"ORDER BY abs({col} - ({float(v)!r})) LIMIT {NEAR + 1}")
                pairs = list(zip(near["x"], near["n"]))
                at = next((int(n) for x, n in pairs if x == v), 0)
                others = [int(n) for x, n in pairs if x != v]
                if others and at >= SENTINEL_MIN_SHARE * nonnull and at >= SENTINEL_RATIO * max(others):
                    value = v.item() if hasattr(v, "item") else v
                    out.append({"column": c["name"], "kind": "sentinel_value",
                                "evidence": {"value": value, "count": at, "of": nonnull, "edge": edge,
                                             "next_most_frequent_nearby": max(others)}})
    return out


def scan_table(run: Callable[[str], DataFrame], relation: str, table: str) -> list[dict]:
    """Returns a table's pitfalls, found from a fixed random sample of at most SAMPLE_ROWS of its rows."""
    types = describe(run, relation)
    rows = int(_scalar(run(f"SELECT count(*) FROM {relation}")) or 0)
    select = ", ".join(f"left({_quote(c)}, {SCAN_CHARS}) AS {_quote(c)}" if "VARCHAR" in t.upper() else _quote(c)
                       for c, t in types.items())
    sample = f" USING SAMPLE reservoir({SAMPLE_ROWS} ROWS) REPEATABLE (7)" if rows > SAMPLE_ROWS else ""
    run(f"CREATE OR REPLACE TABLE {_SAMPLE} AS SELECT {select} FROM {relation}{sample}")
    try:
        profiled = int(_scalar(run(f"SELECT count(*) FROM {_SAMPLE}")) or 0)
        profile = {"table": table, "rows": rows,
                   "columns": [_column(run, _SAMPLE, c, types[c], profiled) for c in types]}
        if rows > SAMPLE_ROWS:
            profile["sampled_rows"] = profiled
        return from_profile(profile) + from_sample(run, _SAMPLE, profile)
    finally:
        run(f"DROP TABLE IF EXISTS {_SAMPLE}")


class DataPitfalls:
    """Builds, stores and loads the pitfalls of datasets' tables."""

    def __init__(self, config: Config, catalog: Catalog) -> None:
        self.config, self.catalog = config, catalog
        self.root = config.index_root / "data_pitfalls"

    def _path(self, dataset_name: str) -> Path:
        return self.root / f"{dataset_name}.json"

    def _fingerprint(self, dataset_name: str) -> str:
        return f"{VERSION}|{self.catalog.fingerprint(dataset_name)}"

    def load(self, dataset_name: str) -> dict[str, list[dict]] | None:
        """Returns {table: [pitfall]} of a dataset, or None if missing or stale."""
        path = self._path(dataset_name)
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            return None
        cached = _cache.get(str(path))
        if cached is None or cached[0] != mtime:
            try:
                cached = (mtime, json.loads(path.read_text()))
            except ValueError:
                return None
            _cache[str(path)] = cached
        stored = cached[1]
        return stored["tables"] if stored.get("fingerprint") == self._fingerprint(dataset_name) else None

    def status(self, dataset_name: str) -> str:
        """Returns "current", "stale" or "missing"."""
        if self.load(dataset_name) is not None:
            return "current"
        return "stale" if self._path(dataset_name).exists() else "missing"

    def build(self, dataset_name: str, force: bool = False, progress: Callable[[int, int, str], None] | None = None) -> bool:
        """Builds the dataset's pitfalls unless current (or `force`); returns whether it built them."""
        if not force and self.load(dataset_name) is not None:
            return False
        con = duckdb.connect()  # Opens its own connection, so the sample never lands in a workspace
        try:
            self.catalog.connector(dataset_name).attach(con, dataset_name)
            run = lambda sql: con.execute(sql).fetchdf()  # noqa: E731
            run(f"SET memory_limit = '{BUILD_MEMORY_LIMIT}'")
            names = [row[0] for row in con.execute(
                "SELECT view_name FROM duckdb_views() WHERE database_name = ? AND NOT internal ORDER BY 1",
                [dataset_name]).fetchall()]
            tables: dict[str, list[dict]] = {}
            for i, name in enumerate(names):
                if progress:
                    progress(i, len(names), name)
                try:
                    found = scan_table(run, f"{_quote(dataset_name)}.{_quote(name)}", name)
                except Exception as exc:  # Keeps going when one table fails
                    found = [{"column": None, "kind": "scan_error", "evidence": {"error": str(exc)[:200]}}]
                if found:
                    tables[name] = found
            if progress:
                progress(len(names), len(names), "done")
        finally:
            con.close()
        self.root.mkdir(parents=True, exist_ok=True)
        staging = self._path(dataset_name).with_suffix(".json.tmp")
        staging.write_text(json.dumps({
            "fingerprint": self._fingerprint(dataset_name),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tables": tables,
        }, ensure_ascii=False, default=str))
        os.replace(staging, self._path(dataset_name))
        return True



NOTE = ("These are possible problems in the data this code read. They were found automatically, from the data "
        "alone, without looking at the question, so each may or may not matter here. Check the ones that could "
        "change the result.")

_PARSE = re.compile(r"\b(try_cast|cast|to_numeric|astype|float|int|strptime|to_datetime|to_date|try_strptime)\b|::",
                    re.I)
_GROUP = re.compile(r"\b(group\s+by|distinct|nunique|value_counts|groupby|unique|isin|in\s*\(|i?like|contains)|==|=\s*'|!=",
                    re.I)  # Matches code comparing a column's values
# Matches code that handles spelling variants (lower() alone does not).
_NORMALIZE = re.compile(r"\b(regexp_replace|replace|translate|isalnum|levenshtein|damerau_levenshtein|jaro_similarity|"
                        r"jaro_winkler_similarity|jaccard|similarity|fuzz|rapidfuzz|difflib|get_close_matches)\b", re.I)
_CASE = re.compile(r"\b(lower|upper|casefold|ilike)\b", re.I)  # Handles variants that differ only in case
_SPLIT = re.compile(r"\b(split|split_part|regexp_extract|substr|substring|left|str\.extract|partition)\b", re.I)
_AGG = re.compile(r"\b(avg|sum|mean|median|std|stddev|corr|max|min|quantile)\b", re.I)


def mentions(code: str, name: str) -> bool:
    """Returns True if `name` appears in the code as a quoted name or a whole word (case ignored)."""
    low, n = code.lower(), name.lower()
    if any(q + n + q in low for q in ('"', "'", "`")) or f"[{n}]" in low:
        return True
    if re.fullmatch(r"[\w ]+", n):
        return bool(re.search(r"(?<![\w.])" + re.escape(n) + r"(?![\w])", low))
    return n in low


def fires(p: dict, code: str) -> bool:
    """Returns True if code that reads p's table touches pitfall `p` without handling it (by its kind's rule)."""
    kind, col, ev = p["kind"], p["column"], p["evidence"]
    if kind == "status_column":
        return not mentions(code, col)
    if kind == "twin_columns":
        return any(mentions(code, c) for c in ev["columns"])
    if not mentions(code, col):
        return False
    if kind in ("not_a_number", "not_a_date"):
        tokens = {ch for e in ev["examples"] for ch in str(e) if not ch.isalnum() and ch not in " ,.-"}
        return bool(_PARSE.search(code)) and not any(t in code for t in tokens)
    if kind == "mixed_formats":
        return bool(_PARSE.search(code))
    if kind == "spelling_variants":
        case_only = all(len({str(v).lower() for v in g}) == 1 for g in ev["examples"])
        handled = _NORMALIZE.search(code) or (case_only and _CASE.search(code))
        return bool(_GROUP.search(code)) and not handled
    if kind == "shared_prefix":
        return bool(_GROUP.search(code)) and not _SPLIT.search(code)
    if kind == "sentinel_value":
        v = ev["value"]
        literal = str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
        return bool(_AGG.search(code)) and literal not in code
    return False


def _quote_values(values, n: int = 3) -> str:
    return ", ".join(repr(str(v)) for v in values[:n])


def note_text(p: dict) -> str:
    """Returns the note for pitfall `p`, written from its evidence."""
    kind, col, ev = p["kind"], p["column"], p["evidence"]
    if kind == "status_column":
        values = ", ".join(f"{v['value']!r}: {v['count']}" for v in ev["values"])
        return f"`{col}` looks like a column that marks the status of each row ({values}), but the code does not use it."
    if kind == "twin_columns":
        return f"Some columns have nearly the same name: {', '.join(f'`{c}`' for c in ev['columns'])}. Check which one is meant."
    if kind in ("not_a_number", "not_a_date"):
        what = "numbers" if kind == "not_a_number" else "dates"
        return (f"{ev['count']} of {ev['of']} values of `{col}` are not {what}, for example {_quote_values(ev['examples'])}. "
                "A cast turns them into NULL.")
    if kind == "mixed_formats":
        shapes = _quote_values([s["shape"] for s in ev["shapes"]])
        return f"`{col}` is written in more than one format (with digits shown as 9: {shapes}). Check that the parsing handles each format."
    if kind == "spelling_variants":
        examples = "; ".join(" / ".join(repr(v) for v in g[:3]) for g in ev["examples"][:2])
        return (f"`{col}` has values that may be the same thing written differently. They become equal once case, "
                f"spaces and punctuation are removed, so lower() or ILIKE alone does not match them all. For example: "
                f"{examples}.")
    if kind == "shared_prefix":
        examples = "; ".join(" / ".join(repr(v) for v in g[:2]) for g in ev["examples"][:2])
        return f"Some values of `{col}` share the part before ':' or '@', for example {examples}. Check whether they should count as one."
    if kind == "sentinel_value":
        return (f"{ev['count']} of {ev['of']} values of `{col}` are exactly {ev['value']}, its {ev['edge']}imum. It may "
                "be a code for missing or capped values.")
    return f"A possible pitfall in `{col}` ({kind})."


# Orders the notes when more apply than a reply can carry.
KIND_PRIORITY = ["status_column", "spelling_variants", "shared_prefix", "not_a_number", "not_a_date", "twin_columns",
                 "mixed_formats", "sentinel_value"]


def notes(code: str, tables: list[tuple[str, str]], pitfalls_of: Callable[[str], dict[str, list[dict]] | None],
          kinds: set[str], warned: set[tuple], limit: int) -> list[str]:
    """Returns notes for the pitfalls of `tables` the code touches without handling, not yet in `warned`."""
    if not code or limit <= 0:
        return []
    found = []
    for order, (dataset, table) in enumerate(tables):
        for p in (pitfalls_of(dataset) or {}).get(table, []):
            pid = (dataset, table, p.get("column"), p["kind"])
            if p["kind"] in kinds and p.get("column") and pid not in warned and fires(p, code):
                rank = KIND_PRIORITY.index(p["kind"]) if p["kind"] in KIND_PRIORITY else len(KIND_PRIORITY)
                found.append((rank, order, pid, f"{table}: {note_text(p)}"))
    found.sort(key=lambda f: (f[0], f[1]))
    chosen = found[:limit]
    warned.update(pid for _, _, pid, _ in chosen)
    return [text for _, _, _, text in chosen]



_VARIANT_LIMIT = 10  # Caps the values a variant note lists
_STRING = r"'((?:[^']|'')*)'"


def filtered_literals(code: str, column: str) -> list[tuple[str, str, bool]]:
    """Returns (operator, literal, case-folded) for each literal the code compares `column` with."""
    col = r'(?:\w+\.)?"?' + re.escape(column) + r'"?'
    wrapped = r"(?:(lower|upper|trim)\s*\(\s*)?" + col + r"\s*\)?"
    out = []
    for m in re.finditer(wrapped + r"\s*(==|=|\bilike\b|\blike\b)\s*" + _STRING, code, re.I):
        fn, op, literal = (m.group(1) or "").lower(), m.group(2).lower(), m.group(3).replace("''", "'")
        out.append((op, literal, fn in ("lower", "upper") or op == "ilike"))
    for m in re.finditer(wrapped + r"\s+in\s*\(([^)]*)\)", code, re.I):
        fn = (m.group(1) or "").lower()
        out += [("=", v.replace("''", "'"), fn in ("lower", "upper")) for v in re.findall(_STRING, m.group(2))]
    return out


def _matches(value: str, op: str, literal: str, folded: bool) -> bool:
    """Returns whether the code's own comparison keeps `value` (LIKE's % and _ as wildcards)."""
    v, lit = (value.lower(), literal.lower()) if folded else (value, literal)
    if op in ("=", "=="):
        return v.strip() == lit.strip() if folded else v == lit
    pattern = "".join(".*" if ch == "%" else "." if ch == "_" else re.escape(ch) for ch in lit)
    return re.fullmatch(pattern, v, re.S) is not None


def _squeezed(text: str) -> str:
    return re.sub(r"[^0-9a-z]", "", text.lower())


def variant_misses(code: str, tables: list[tuple[str, str]], pitfalls_of: Callable[[str], dict[str, list[dict]] | None],
                   run: Callable[[str], DataFrame], warned: set[tuple]) -> tuple[list[str], set[tuple]]:
    """Returns notes listing the spelling variants a filter's literal misses, and the pitfalls they cover."""
    found, covered = [], set()
    for dataset, table in tables:
        for p in (pitfalls_of(dataset) or {}).get(table, []):
            if p["kind"] != "spelling_variants" or not p.get("column"):
                continue
            col = p["column"]
            for op, literal, folded in filtered_literals(code, col):
                key = ("variant", dataset, table, col, op, literal, folded)
                core = _squeezed(literal)
                if key in warned or not core:
                    continue
                warned.add(key)
                contains = op in ("like", "ilike") and literal.strip().startswith("%") and literal.strip().endswith("%")
                squeezed = f"regexp_replace(lower(CAST({_quote(col)} AS VARCHAR)), '[^0-9a-z]', '', 'g')"
                test = f"LIKE '%{core}%'" if contains else f"= '{core}'"
                try:
                    rows = run(f"SELECT CAST({_quote(col)} AS VARCHAR) AS v, count(*) AS n FROM {_quote(dataset)}."
                               f"{_quote(table)} WHERE {squeezed} {test} GROUP BY 1 ORDER BY 2 DESC LIMIT 200")
                except Exception:
                    continue
                missed = [(str(v), int(n)) for v, n in zip(rows["v"], rows["n"])
                          if v is not None and not _matches(str(v), op, literal, folded)]
                if not missed:
                    continue
                shown = ", ".join(f"{v!r} ({n} row{'s' if n != 1 else ''})" for v, n in missed[:_VARIANT_LIMIT])
                more = f", and {len(missed) - _VARIANT_LIMIT} more" if len(missed) > _VARIANT_LIMIT else ""
                how = "contain" if contains else "equal"
                found.append(f"{table}: your filter on `{col}` with {literal!r} misses some values. These values {how} "
                             f"it once case, spaces and punctuation are ignored: {shown}{more}.")
                covered.add((dataset, table, col, "spelling_variants"))
    return found, covered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help="registered datasets (default: all)")
    parser.add_argument("--force", action="store_true", help="rebuild even if current")
    args = parser.parse_args()
    logging.disable(logging.INFO)
    config = Config()
    catalog = Catalog(config)
    names = args.datasets or catalog.names()
    pitfalls = DataPitfalls(config, catalog)
    built, start = [], time.monotonic()
    with tqdm(names, desc="data pitfalls", unit="dataset", position=0) as bar:
        for name in bar:
            bar.set_postfix_str(name)
            with tqdm(desc=f"  {name}", unit="table", position=1, leave=False) as tables:
                def progress(done: int, total: int, what: str) -> None:
                    tables.total = total
                    tables.n = done
                    tables.set_postfix_str(what[:40])
                    tables.refresh()

                if pitfalls.build(name, force=args.force, progress=progress):
                    built.append(name)
    print(f"data pitfalls: {len(built)} built, {len(names) - len(built)} current ({time.monotonic() - start:.0f}s)")


if __name__ == "__main__":
    main()

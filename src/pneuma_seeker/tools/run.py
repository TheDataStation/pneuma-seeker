import functools
import io
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import scipy

from pneuma_seeker.data.workspace import Workspace
from pneuma_seeker.text import dataframe_to_text

MAX_ROWS = 1000  # Renders at most this many rows of a table result
READS = ("select", "with", "from", "describe", "show", "summarize")  # Starts the only statements sql() runs
RESET = "The database connection was reset after this internal error. Run the code again. If it fails the same way, write it another way."


@dataclass
class Run:
    ok: bool
    frame: pd.DataFrame | None = None  # Holds the result when it is a table
    value: Any = None  # Holds the result when it is not a table
    error: str = ""
    printed: str = ""  # Holds what the code printed


def as_frame(value: Any) -> pd.DataFrame | None:
    """
    Returns a result as a table: a DataFrame as it is, a Series as one column, a list of records (or of values)
    as rows, a dict of values as one row, a scalar as one cell; None if it has no table form.
    """
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, pd.Series):
        return value.to_frame(name=value.name if value.name is not None else "value")
    if isinstance(value, (list, tuple)) and value:
        if all(isinstance(v, dict) for v in value):
            return pd.DataFrame(list(value))
        if all(v is None or isinstance(v, (str, int, float, bool, np.generic)) for v in value):
            return pd.DataFrame({"result": list(value)})
        return None
    if isinstance(value, dict) and value and all(not isinstance(v, (list, dict, tuple)) for v in value.values()):
        return pd.DataFrame([value])
    if value is None or isinstance(value, (str, int, float, bool, np.generic)):
        return pd.DataFrame({"result": [value]}) if value is not None else None
    return None


def _failed(workspace: Workspace, exc: Exception) -> Run:
    if isinstance(exc, (duckdb.InternalException, duckdb.FatalException)):
        workspace.reopen()
        return Run(False, error=f"{exc}\n{RESET}")
    return Run(False, error=f"{type(exc).__name__}: {exc}")


def read_only(workspace: Workspace, query: str) -> pd.DataFrame:
    """Runs one statement that only reads (READS) and returns its result; raises ValueError for any other."""
    statement = query.strip().rstrip(";").strip()
    words = statement.split(None, 1)
    if not words or words[0].lower() not in READS or ";" in statement:
        raise ValueError("sql() only reads data: give it one SELECT, WITH, FROM, DESCRIBE, SHOW or SUMMARIZE statement.")
    return workspace.execute(statement)


def run_python(workspace: Workspace, code: str, names: dict[str, Any] | None = None,
               require_result: bool = True) -> Run:
    """
    Runs Python with pandas (pd), numpy (np), scipy and `sql(query)` (a DataFrame, read-only), plus `names`; its result is
    the variable `result` (which `require_result` makes required), kept whole.
    """
    printed = io.StringIO()  # Captures the code's print output for this run
    env: dict[str, Any] = {"pd": pd, "np": np, "scipy": scipy, "sql": lambda query: read_only(workspace, query),
                           "print": functools.partial(print, file=printed), **(names or {})}
    try:
        compile(code, "<code>", "exec")
    except SyntaxError as exc:
        first = code.split(None, 1)[0].upper() if code.strip() else ""
        hint = " This runs as Python: run SQL through sql(\"...\")." if first in ("SELECT", "WITH") else ""
        return Run(False, error=f"SyntaxError: {exc}.{hint}")
    try:
        with workspace.held():
            exec(code, env)
    except Exception as exc:
        run = _failed(workspace, exc)
        run.printed = printed.getvalue()
        return run
    out = printed.getvalue()
    if "result" not in env:
        if not require_result:
            return Run(True, printed=out)
        return Run(False, error="The code ran but did not set `result`. Assign what it found to `result`.", printed=out)
    value = env["result"]
    frame = as_frame(value)
    if frame is None:
        return Run(True, value=value, printed=out)
    return Run(True, frame=frame, printed=out)


def render(run: Run, empty: str = "Ran.") -> str:
    """Returns what a run gave as text: what it printed, then its result (a table of at most MAX_ROWS rows)."""
    if not run.ok:
        result = run.error
    elif run.frame is not None:
        rows = len(run.frame)
        result = f"{rows} row{'s' if rows != 1 else ''}:\n" + dataframe_to_text(run.frame.head(MAX_ROWS))
        if rows > MAX_ROWS:
            result += f"\n(These are the first {min(rows, MAX_ROWS)} rows. The result has more; aggregate or filter it to see the rest.)"
    else:
        result = empty if run.value is None else repr(run.value)
    return f"Printed:\n{run.printed.rstrip()}\n\n{result}" if run.printed.strip() else result

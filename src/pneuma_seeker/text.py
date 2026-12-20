import json
import re

from pandas import NA, DataFrame, isna


def _cell(value) -> str:
    if value is None or (isinstance(value, float) and isna(value)) or value is NA:
        return "NULL"
    return f"{value:.12g}" if isinstance(value, float) else " ".join(str(value).split())  # Shows 12 digits, so no value is rounded off


def dataframe_to_text(df: DataFrame) -> str:
    """
    Renders a DataFrame for a model to read: a header line, then one line per row, cells separated by " | "
    (not padded). Nothing is cut; an empty result says so, so it reads as an answer (nothing matched).
    """
    header = " | ".join(str(c) for c in df.columns)
    if df.empty:
        return f"{header}\n(no rows)"
    return "\n".join([header] + [" | ".join(_cell(v) for v in row) for row in df.itertuples(index=False, name=None)])


def clean_column_table_name(name):
    """Cleans and normalizes column/table names."""
    name = name.lower()
    # Replaces symbols with words
    name = name.replace("$", "usd")
    name = name.replace("%", "percentage")
    name = name.replace("#", "num")
    # Replaces spaces and hyphens with underscores
    name = name.replace("-", "_").replace(" ", "_")
    # Replaces parentheses with underscores
    name = name.replace("(", "_").replace(")", "_")
    # Replaces anything not a letter, digit or underscore
    name = re.sub(r"[^0-9a-z_]", "_", name)
    # Collapses repeated underscores
    name = re.sub(r"_+", "_", name)
    # Strips leading and trailing underscores
    name = name.strip("_")
    return name


def parse_json(json_string: str) -> dict:
    """Parses JSON, ignoring code fences and text around it. Raises ValueError."""
    if not isinstance(json_string, str):
        raise ValueError("Input must be a string")
    json_string = json_string.strip()
    json_string = re.sub(r"^```(?:json)?\s*", "", json_string)
    json_string = re.sub(r"\s*```$", "", json_string)
    json_string = json_string.strip()

    decoder = json.JSONDecoder()
    try:
        obj, _end = decoder.raw_decode(json_string)
    except json.JSONDecodeError:
        # Takes the first JSON-looking region, ignoring text around it.
        match = re.search(r"[\[{]", json_string)
        if not match:
            raise ValueError("Invalid JSON string")
        try:
            obj, _end = decoder.raw_decode(json_string[match.start() :])
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON string") from exc

    if not isinstance(obj, dict):
        raise ValueError("Invalid JSON string")
    return obj

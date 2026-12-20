import argparse
import logging
from collections import Counter
from pathlib import Path

import duckdb
from tqdm import tqdm

from pneuma_seeker.config import Config
from pneuma_seeker.data.benchmark_files import metadata_rows, sources, stray_files
from pneuma_seeker.data.catalog import Catalog
from pneuma_seeker.data.connectors import build
from pneuma_seeker.data.connectors.base import clean_names
from pneuma_seeker.discovery.index import Discovery
from pneuma_seeker.pitfalls.data_pitfalls import DataPitfalls


def table_names(connector) -> dict[str, tuple[str, dict[str, str]]]:
    """
    Returns {lowercased source table: (table as Pneuma-Seeker names it, {lowercased source column: column as Pneuma-Seeker
    names it})}, since Pneuma-Seeker cleans names.
    """
    con = duckdb.connect()
    try:
        relations = connector.relations(con, "dataset")
        out = {}
        for (table, relation), clean_table in zip(relations.items(), clean_names(list(relations))):
            columns = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()]
            out[table.lower()] = (clean_table, {c.lower(): n for c, n in zip(columns, clean_names(columns))})
        return out
    finally:
        con.close()


def descriptions_from(rows: list[dict], names: dict[str, tuple[str, dict[str, str]]]) -> tuple[dict, list[str]]:
    """
    Returns (a dataset's {"dataset", "tables", "columns"} descriptions from its metadata.csv rows, the rows
    naming a table or column that does not exist).
    """
    out: dict = {"dataset": "", "tables": {}, "columns": {}}
    unmatched = []
    for row in rows:
        table, column, description = row["table_name"], row["column_name"], row["description"].strip()
        if not description:
            continue
        if not table:
            out["dataset"] = description
            continue
        found = names.get(table.lower()) or names.get(Path(table).stem.lower())
        if found is None:
            unmatched.append(f"table {table}")
            continue
        clean_table, columns = found
        if not column:
            out["tables"][clean_table] = description
        elif column.lower() in columns:
            out["columns"].setdefault(clean_table, {})[columns[column.lower()]] = description
        else:
            unmatched.append(f"column {table}.{column}")
    return out, unmatched


class BenchmarkSetup:
    """Registers the benchmark datasets of one folder in Pneuma-Seeker and builds their indices."""

    def __init__(self, config: Config, root: Path, postgres_host: str) -> None:
        self.config, self.root = config, root
        self.catalog = Catalog(config)
        self.sources = sources(root, postgres_host)

    def run(self) -> None:
        if stray := stray_files(self.root):
            raise SystemExit("These would be read as tables; the descriptions are in <benchmark>/metadata.csv. "
                             "Remove them first:\n  " + "\n  ".join(str(p) for p in stray))
        stale = [name for name in self.catalog.names() if name not in self.sources]
        for name in stale:
            self.catalog.remove(name)
        if stale:
            print(f"unregistered (no longer in {self.root}): {', '.join(stale)}")
        states: Counter = Counter()
        unmatched: list[str] = []
        with tqdm(self.sources.items(), desc="register", unit="dataset") as bar:
            for name, src in bar:
                bar.set_postfix_str(name)
                connector = build(src["type"], src["config"])
                ok, error, _ = connector.health_check()
                if not ok:
                    raise SystemExit(f"{name}: {error}")
                states["registered" if self.catalog.register(name, src["type"], src["config"]) else "unchanged"] += 1
                rows = [r for r in metadata_rows(self.root, src["benchmark"]) if r["database"] == src["database"]]
                described, missing = descriptions_from(rows, table_names(connector))
                self.catalog.set_descriptions(name, described)
                unmatched += [f"{name}: {m}" for m in missing]
        print("datasets: " + ", ".join(f"{n} {state}" for state, n in sorted(states.items()))
              + f"; descriptions: {len(unmatched)} unmatched" + (f" {unmatched[:10]}" if unmatched else ""))
        self.build_layouts()
        self.build_indices()

    def build_layouts(self) -> None:
        """Stores the layout of each CSV file whose layout is missing or stale (CSV folders only)."""
        folders = [name for name, src in self.sources.items() if src["type"] == "csv_dir"]
        stored = 0
        for name in tqdm(folders, desc="CSV layouts", unit="dataset"):
            stored += self.catalog.connector(name).build_layouts()
        print(f"CSV layouts: {stored} stored, the rest current")

    def build_indices(self) -> None:
        """Builds each dataset's discovery index and data pitfalls, unless current."""
        discovery = Discovery(self.config, self.catalog, None)
        pitfalls = DataPitfalls(self.config, self.catalog)
        indices, built_pitfalls = Counter(), Counter()
        with tqdm(self.sources, desc="index", unit="dataset", position=0) as bar:
            for name in bar:
                bar.set_postfix_str(f"{name} (discovery)")
                if discovery.status(name) == "current":
                    indices["current"] += 1
                else:
                    discovery.rebuild(name)
                    indices["built"] += 1
                bar.set_postfix_str(f"{name} (data pitfalls)")
                built_pitfalls["built" if pitfalls.build(name) else "current"] += 1
        print("discovery indices: " + ", ".join(f"{n} {state}" for state, n in sorted(indices.items())))
        print("data pitfalls: " + ", ".join(f"{n} {state}" for state, n in sorted(built_pitfalls.items())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="the benchmarks folder")
    parser.add_argument("--postgres-host", default="localhost",
                        help="host of DataAgentBench's Postgres databases (default: localhost)")
    parser.add_argument("--verbose", action="store_true", help="also show the logs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    BenchmarkSetup(Config(), Path(args.root), args.postgres_host).run()


if __name__ == "__main__":
    main()

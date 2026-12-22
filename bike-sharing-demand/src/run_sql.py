"""Run the SQL analysis on the SYNTHETIC bike rentals data.

Loads every CSV file in data/ into an in-memory SQLite database (one table per
file, named after the file), splits sql/queries.sql into statements, runs each
one and prints its description and the first rows of the result.

Run from the project root:
    python src/run_sql.py
"""
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
SQL_PATH = PROJECT_DIR / "sql" / "queries.sql"

MAX_ROWS = 24  # enough to show a full 24-hour profile
DESCRIPTION_PATTERN = re.compile(r"^--\s*(Q\d+:.*)$")


def load_tables(conn: sqlite3.Connection, data_dir: Path = DATA_DIR) -> dict:
    """Load all CSV files of a folder into SQLite tables.

    Timestamps stay as ``YYYY-MM-DD HH:MM:SS`` text, which SQLite date
    functions understand directly.

    Args:
        conn: Open SQLite connection.
        data_dir: Folder that contains the CSV files.

    Returns:
        Dict mapping each table name to its number of rows.

    Raises:
        FileNotFoundError: If the folder has no CSV files.
    """
    csv_paths = sorted(Path(data_dir).glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(
            f"No CSV files in {data_dir}. Run `python src/data_generator.py` first."
        )
    row_counts = {}
    for path in csv_paths:
        table = pd.read_csv(path)
        table.to_sql(path.stem, conn, index=False, if_exists="replace")
        row_counts[path.stem] = len(table)
    return row_counts


def split_queries(sql_text: str) -> list:
    """Split the text of a SQL file into described statements.

    ``sqlite3.complete_statement`` decides where a statement ends, so
    semicolons inside comments or string literals do not break the split.

    Args:
        sql_text: Content of the SQL file.

    Returns:
        List of ``(description, statement)`` tuples in file order.

    Raises:
        ValueError: If a statement has no ``-- Q<n>:`` line or no closing
            semicolon.
    """
    queries = []
    description = None
    buffer = []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if not buffer:
            # Between statements: pick up the description, skip other comments
            match = DESCRIPTION_PATTERN.match(stripped)
            if match:
                description = match.group(1)
                continue
            if not stripped or stripped.startswith("--"):
                continue
        buffer.append(line)
        statement = "\n".join(buffer)
        if sqlite3.complete_statement(statement):
            if description is None:
                raise ValueError(f"Statement without a '-- Q<n>:' line:\n{statement}")
            queries.append((description, statement))
            description = None
            buffer = []
    if buffer:
        raise ValueError("Last statement is missing its closing semicolon")
    return queries


def main() -> None:
    """Load the data, run every query and print the results."""
    queries = split_queries(SQL_PATH.read_text(encoding="utf-8"))
    with closing(sqlite3.connect(":memory:")) as conn:
        for name, n_rows in load_tables(conn).items():
            print(f"Loaded table {name}: {n_rows} rows (synthetic data)")

        for description, statement in queries:
            result = pd.read_sql_query(statement, conn)
            print(f"\n=== {description} ===")
            print(result.head(MAX_ROWS).to_string(index=False))
            print(f"({min(len(result), MAX_ROWS)} of {len(result)} rows shown)")

    print(f"\nRan {len(queries)} queries from {SQL_PATH}")


if __name__ == "__main__":
    main()

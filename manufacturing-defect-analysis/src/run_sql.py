"""Run the SQL queries in sql/queries.sql on the SYNTHETIC manufacturing data.

Run from the project root:
    python src/run_sql.py

The two CSV files in data/ are loaded into an in-memory SQLite database
(pandas.to_sql). The query file is split into statements; each query is
preceded by a comment line starting with '-- Q<n>:' that describes it.
For each query the description and the first rows of the result are printed.

Create the data first with: python src/data_generator.py
"""

from pathlib import Path
import sqlite3
import sys

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
SQL_FILE = PROJECT_DIR / "sql" / "queries.sql"

MAX_ROWS_SHOWN = 10


def load_database() -> sqlite3.Connection:
    """Load both CSV tables into a new in-memory SQLite database."""
    batches_path = DATA_DIR / "production_batches.csv"
    defects_path = DATA_DIR / "defects.csv"
    if not batches_path.exists() or not defects_path.exists():
        sys.exit("Data files not found. Run: python src/data_generator.py")

    conn = sqlite3.connect(":memory:")
    # Dates stay as text (YYYY-MM-DD), which is how the SQL queries treat them
    pd.read_csv(batches_path).to_sql("production_batches", conn, index=False)
    pd.read_csv(defects_path).to_sql("defects", conn, index=False)
    return conn


def split_queries(sql_text: str) -> list[tuple[str, str]]:
    """Split the SQL file into (description, statement) pairs.

    A query starts after a line beginning with '-- Q<n>:' and ends at the first
    complete statement (terminated by a semicolon). Other comment lines and
    text outside queries are ignored.
    """
    queries: list[tuple[str, str]] = []
    description = None
    buffer = ""
    for line in sql_text.splitlines():
        if line.startswith("-- Q") and ":" in line:
            description = line[3:].strip()
            buffer = ""
            continue
        if description is None:
            continue  # header comments before the first query
        buffer += line + "\n"
        if sqlite3.complete_statement(buffer):
            queries.append((description, buffer.strip()))
            description = None
            buffer = ""
    return queries


def main() -> None:
    """Load the data, run every query in queries.sql and print the first rows."""
    if not SQL_FILE.exists():
        sys.exit(f"SQL file not found: {SQL_FILE}")

    conn = load_database()
    queries = split_queries(SQL_FILE.read_text(encoding="utf-8"))
    print(f"Loaded tables into in-memory SQLite. Queries found: {len(queries)}")

    for description, statement in queries:
        print(f"\n=== {description} ===")
        result = pd.read_sql_query(statement, conn)
        print(f"({len(result)} rows, showing up to {MAX_ROWS_SHOWN})")
        print(result.head(MAX_ROWS_SHOWN).to_string(index=False))

    conn.close()


if __name__ == "__main__":
    main()

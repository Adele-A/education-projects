"""Run the SQL queries in sql/queries.sql on the SYNTHETIC course data.

Loads the three CSV files from data/ into an in-memory SQLite database,
splits sql/queries.sql into statements, runs each one and prints its
description (the '-- Q<n>:' comment) and the first rows of the result.

Run from the project root (after python src/data_generator.py):
    python src/run_sql.py
"""

import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
SQL_FILE = PROJECT_DIR / "sql" / "queries.sql"

TABLES = ["learners", "courses", "enrollments"]
MAX_ROWS = 10  # rows printed per query

pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 30)


def load_database() -> sqlite3.Connection:
    """Create an in-memory database with one table per CSV file."""
    missing = [t for t in TABLES if not (DATA_DIR / f"{t}.csv").exists()]
    if missing:
        print(f"Missing files in data/: {', '.join(t + '.csv' for t in missing)}. "
              "Run 'python src/data_generator.py' first.")
        sys.exit(1)
    conn = sqlite3.connect(":memory:")
    for table in TABLES:
        # Dates stay as ISO text, which SQLite handles with strftime()
        pd.read_csv(DATA_DIR / f"{table}.csv").to_sql(table, conn, index=False)
    return conn


def split_queries(sql_text: str) -> list:
    """Split the SQL file into (description, statement) pairs.

    Statements are separated by semicolons. The description is the comment
    line starting with '-- Q<n>:'. Chunks without any SQL code are skipped.
    """
    queries = []
    for chunk in sql_text.split(";"):
        description = None
        code_lines = []
        for line in chunk.splitlines():
            stripped = line.strip()
            if re.match(r"--\s*Q\d+:", stripped):
                description = stripped.lstrip("-").strip()
            elif stripped and not stripped.startswith("--"):
                code_lines.append(line)
        if code_lines:
            statement = "\n".join(code_lines).strip()
            queries.append((description or "(no description)", statement))
    return queries


def main() -> None:
    if not SQL_FILE.exists():
        print("Missing sql/queries.sql.")
        sys.exit(1)
    conn = load_database()
    queries = split_queries(SQL_FILE.read_text(encoding="utf-8"))
    print(f"Loaded tables: {', '.join(TABLES)}. Running {len(queries)} queries.")

    for description, statement in queries:
        print("\n" + "=" * 70)
        print(description)
        print("=" * 70)
        result = pd.read_sql_query(statement, conn)
        print(f"({len(result)} rows, showing up to {MAX_ROWS})")
        print(result.head(MAX_ROWS).to_string(index=False))
    conn.close()


if __name__ == "__main__":
    main()

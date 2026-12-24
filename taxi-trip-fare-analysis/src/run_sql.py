"""Run the SQL analysis on the SYNTHETIC taxi data.

Loads data/zones.csv and data/trips.csv into an in-memory SQLite database,
runs every query in sql/queries.sql and prints the first rows of each result.
Run src/data_generator.py first, then from the project root: python src/run_sql.py
"""
import re
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
QUERIES_PATH = PROJECT_DIR / "sql" / "queries.sql"

TABLES = ("zones", "trips")
MAX_ROWS = 15
QUESTION_PATTERN = re.compile(r"^--\s*(Q\d+):\s*(.*)$")


def load_database():
    """Return an in-memory SQLite connection holding one table per CSV file."""
    paths = {name: DATA_DIR / f"{name}.csv" for name in TABLES}
    if not all(path.exists() for path in paths.values()):
        raise SystemExit("Data files not found. Run: python src/data_generator.py")

    connection = sqlite3.connect(":memory:")
    for name, path in paths.items():
        # Dates stay as ISO text, which SQLite's strftime() understands
        pd.read_csv(path).to_sql(name, connection, index=False)
    return connection


def split_statements(script):
    """Split an SQL script into statements, keeping their leading comments.

    sqlite3.complete_statement() is used instead of splitting on ';', so a
    semicolon inside a comment or a string does not break a query apart.
    """
    statements, buffer = [], ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statements.append(buffer.strip())
            buffer = ""

    # Only blank lines and comments may follow the last statement
    leftover = [line.strip() for line in buffer.splitlines()]
    if any(line and not line.startswith("--") for line in leftover):
        raise ValueError("Unterminated SQL statement (missing ';')")
    return statements


def get_description(statement):
    """Return (label, question) from the '-- Q<n>:' comment of a statement.

    Comment lines directly after the marker are treated as part of the question.
    """
    label, parts = None, []
    for line in statement.splitlines():
        line = line.strip()
        match = QUESTION_PATTERN.match(line)
        if match:
            label, parts = match.group(1), [match.group(2)]
        elif label and line.startswith("--"):
            parts.append(line.lstrip("- "))
        elif label:
            break

    if label is None:
        raise ValueError("Query without a '-- Q<n>:' comment")
    return label, " ".join(parts)


def main():
    """Load the data, run all queries and print their first rows."""
    statements = split_statements(QUERIES_PATH.read_text(encoding="utf-8"))
    connection = load_database()
    print("Note: all data is synthetic.")
    try:
        for statement in statements:
            label, question = get_description(statement)
            result = pd.read_sql_query(statement, connection)
            print(f"\n=== {label}: {question} ===")
            print(result.head(MAX_ROWS).to_string(index=False))
            print(f"(showing {min(len(result), MAX_ROWS)} of {len(result)} rows)")
    finally:
        connection.close()


if __name__ == "__main__":
    main()

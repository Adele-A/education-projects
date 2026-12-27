"""Run the SQL analysis on the SYNTHETIC review data with sqlite3.

Run from the project root, after the data has been generated:
    python src/run_sql.py
"""
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
SQL_PATH = PROJECT_DIR / "sql" / "queries.sql"

TABLES = ["products", "reviews"]  # each is loaded from data/<name>.csv
MAX_ROWS = 10  # rows printed per query


def load_database(connection: sqlite3.Connection) -> None:
    """Load every CSV file into a table of the same name."""
    for table in TABLES:
        path = DATA_DIR / f"{table}.csv"
        if not path.exists():
            raise SystemExit("Data files not found. Run: python src/data_generator.py")
        # Dates stay as ISO text, which SQLite can compare and slice directly.
        pd.read_csv(path).to_sql(table, connection, index=False)


def split_statements(script: str) -> list[str]:
    """Split an SQL script into single statements.

    sqlite3.complete_statement recognises semicolons inside strings and comments,
    which a plain split(";") would not. Each statement must end on its own line.
    """
    statements: list[str] = []
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statements.append(buffer.strip())
            buffer = ""
    # Only blank lines and comments may follow the last statement.
    leftover = [line.strip() for line in buffer.splitlines()]
    if any(line and not line.startswith("--") for line in leftover):
        raise ValueError("The SQL script ends with a statement without ';'")
    return statements


def describe(statement: str) -> str:
    """Return the '-- Q<n>:' comment block that precedes a statement."""
    description = []
    for line in statement.splitlines():
        line = line.strip()
        if line.startswith("-- Q"):
            description.append(line[3:])
        elif description and line.startswith("--"):
            description.append(line[2:].strip())
        elif description:
            break  # the SQL itself starts here
    if not description:
        raise ValueError("Every query needs a '-- Q<n>:' comment before it")
    return "\n".join(description)


def main() -> None:
    """Load the data, run each query and print its first rows."""
    if not SQL_PATH.exists():
        raise SystemExit("Query file not found: sql/queries.sql")
    statements = split_statements(SQL_PATH.read_text(encoding="utf-8"))

    print("SQL analysis of SYNTHETIC review data")
    connection = sqlite3.connect(":memory:")
    try:
        load_database(connection)
        for statement in statements:
            print(f"\n=== {describe(statement)}")
            result = pd.read_sql_query(statement, connection)
            if result.empty:
                print("(no rows)")
                continue
            print(result.head(MAX_ROWS).to_string(index=False, max_colwidth=90))
            print(f"Rows shown: {min(len(result), MAX_ROWS)} of {len(result)}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()

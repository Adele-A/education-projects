"""Run the SQL analysis of the SYNTHETIC car insurance data.

Loads data/policies.csv and data/claims.csv into an in-memory SQLite database,
runs every statement in sql/queries.sql and prints each query's description and
first result rows.

Run from the project root (after python src/data_generator.py):
    python src/run_sql.py
"""

import re
import sqlite3

import pandas as pd

from eda import DATA_DIR, PROJECT_DIR, print_header

SQL_PATH = PROJECT_DIR / "sql" / "queries.sql"
MAX_ROWS = 12  # enough to show all months of the monthly query
QUERY_MARKER = re.compile(r"^--\s*Q\d+:")


def load_database() -> sqlite3.Connection:
    """Create an in-memory database with the tables policies and claims.

    Dates are deliberately not parsed, so they are stored as 'YYYY-MM-DD' text,
    which SQLite date functions and comparisons handle directly.
    """
    paths = {name: DATA_DIR / f"{name}.csv" for name in ("policies", "claims")}
    if not all(path.exists() for path in paths.values()):
        raise SystemExit("Data files not found. Run first: python src/data_generator.py")

    connection = sqlite3.connect(":memory:")
    for name, path in paths.items():
        pd.read_csv(path).to_sql(name, connection, index=False)
    return connection


def split_statements(script: str) -> list[str]:
    """Split a SQL script into statements, keeping the comments before each one.

    sqlite3.complete_statement recognises semicolons inside comments and string
    literals, so they do not end a statement. Each statement must end at the end
    of a line.
    """
    statements = []
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statements.append(buffer.strip())
            buffer = ""

    # Only blank lines and comments may remain after the last statement
    leftover = [s.strip() for s in buffer.splitlines()]
    if any(s and not s.startswith("--") for s in leftover):
        raise ValueError("The last SQL statement does not end with a semicolon")
    return statements


def extract_description(statement: str) -> str:
    """Return the '-- Q<n>:' comment (including continuation lines) or ''."""
    description = []
    for line in statement.splitlines():
        line = line.strip()
        is_comment = line.startswith("--")
        if QUERY_MARKER.match(line) or (description and is_comment):
            description.append(line.lstrip("-").strip())
        elif description:
            break  # the SQL code starts here
    return " ".join(description)


def main() -> None:
    """Load the data and run all statements of the SQL file."""
    statements = split_statements(SQL_PATH.read_text(encoding="utf-8"))
    connection = load_database()
    print("SQL analysis (synthetic data)")

    try:
        for statement in statements:
            description = extract_description(statement)
            if not description:
                connection.execute(statement)  # setup statement, such as a view
                continue

            result = pd.read_sql_query(statement, connection)
            print_header(description)
            print(result.head(MAX_ROWS).to_string(index=False))
            print(f"({min(len(result), MAX_ROWS)} of {len(result)} rows shown)")
    finally:
        connection.close()


if __name__ == "__main__":
    main()

"""Run the SQL analysis in sql/queries.sql on the SYNTHETIC ad campaign data.

Loads the CSV files into an in-memory SQLite database, runs every query and
prints its description and first rows.

Run from the project root (after python src/data_generator.py):
    python src/run_sql.py
"""
import re
import sqlite3
from contextlib import closing

import pandas as pd

from data_generator import DATA_DIR, PROJECT_DIR

SQL_PATH = PROJECT_DIR / "sql" / "queries.sql"
TABLES = ("touchpoints", "conversions")
MAX_PRINTED_ROWS = 10
HEADER_PATTERN = re.compile(r"^--\s*(Q\d+):\s*(.*)$")


def load_database(connection: sqlite3.Connection) -> None:
    """Load each CSV file into a table of the same name.

    Timestamps are kept as text, which SQLite date functions understand.
    """
    for name in TABLES:
        path = DATA_DIR / f"{name}.csv"
        if not path.exists():
            raise SystemExit(
                f"Missing file data/{path.name}. Run python src/data_generator.py first."
            )
        pd.read_csv(path).to_sql(name, connection, index=False)


def split_statements(script: str) -> list[str]:
    """Split an SQL script into complete statements, keeping their comments.

    sqlite3.complete_statement ignores semicolons inside comments and strings.
    """
    statements = []
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statements.append(buffer.strip())
            buffer = ""

    leftover = [s for s in buffer.splitlines() if s.strip() and not s.lstrip().startswith("--")]
    if leftover:
        raise ValueError("The SQL script ends with a statement without a semicolon")
    return statements


def describe_statement(statement: str) -> tuple[str, str]:
    """Return the label and description from the '-- Q<n>:' comment of a statement.

    Comment lines that directly follow the header are part of the description.
    """
    label = ""
    description = []
    for line in statement.splitlines():
        match = HEADER_PATTERN.match(line)
        if match:
            label = match.group(1)
            description = [match.group(2)]
        elif label and line.startswith("--"):
            description.append(line.lstrip("- "))
        elif label:
            break

    if not label:
        raise ValueError(f"Query without a '-- Q<n>:' comment:\n{statement}")
    return label, "\n".join(description)


def run_queries(connection: sqlite3.Connection, script: str) -> None:
    """Run every query of the script and print its first rows."""
    for statement in split_statements(script):
        label, description = describe_statement(statement)
        result = pd.read_sql_query(statement, connection)

        print(f"\n{'=' * 70}\n{label}: {description}\n{'=' * 70}")
        print(result.head(MAX_PRINTED_ROWS).to_string(index=False))
        print(f"({min(len(result), MAX_PRINTED_ROWS)} of {len(result)} rows shown)")


def main() -> None:
    """Build the database and run the SQL analysis."""
    script = SQL_PATH.read_text(encoding="utf-8")
    # closing() is needed: a sqlite3 connection used in "with" does not close itself
    with closing(sqlite3.connect(":memory:")) as connection:
        load_database(connection)
        print("SQL analysis of SYNTHETIC data")
        run_queries(connection, script)


if __name__ == "__main__":
    main()

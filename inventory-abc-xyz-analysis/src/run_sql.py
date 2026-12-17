"""Run the SQL analysis (sql/queries.sql) on the SYNTHETIC inventory data.

Loads data/products.csv and data/monthly_sales.csv into an in-memory SQLite database,
runs every query from sql/queries.sql and prints its description and the first rows.

Run from the project root:  python src/run_sql.py
(run  python src/data_generator.py  first to create the CSV files)
"""
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
SQL_FILE = PROJECT_DIR / "sql" / "queries.sql"

MAX_ROWS = 10

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def load_database() -> sqlite3.Connection:
    """Load both CSV tables into an in-memory SQLite database."""
    products_path = DATA_DIR / "products.csv"
    sales_path = DATA_DIR / "monthly_sales.csv"
    for path in (products_path, sales_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python src/data_generator.py")
    conn = sqlite3.connect(":memory:")
    # Month stays a plain 'YYYY-MM-DD' text column, which SQLite date functions understand
    pd.read_csv(products_path).to_sql("products", conn, index=False)
    pd.read_csv(sales_path).to_sql("monthly_sales", conn, index=False)
    return conn


def parse_queries(text: str) -> list[tuple[str, str]]:
    """Split the SQL file into (description, sql) pairs.

    Statements are separated by semicolons. The description is the comment line
    starting with '-- Q<n>:'. Other comment lines are ignored.
    """
    queries = []
    for chunk in text.split(";"):
        description = ""
        sql_lines = []
        for line in chunk.splitlines():
            stripped = line.strip()
            if stripped.startswith("--"):
                if stripped.startswith("-- Q") and not description:
                    description = stripped[2:].strip()
            elif stripped:
                sql_lines.append(line)
        sql = "\n".join(sql_lines).strip()
        if sql:
            queries.append((description or "(no description)", sql))
    return queries


def main() -> None:
    if not SQL_FILE.exists():
        raise FileNotFoundError(f"{SQL_FILE} not found")
    conn = load_database()
    queries = parse_queries(SQL_FILE.read_text(encoding="utf-8"))
    print(f"Loaded tables into in-memory SQLite. Running {len(queries)} queries "
          f"from {SQL_FILE.name}")

    for description, sql in queries:
        print(f"\n{'=' * 70}\n{description}\n{'=' * 70}")
        try:
            result = pd.read_sql_query(sql, conn)
        except Exception as exc:  # report the failing query and continue with the next one
            print(f"Query failed: {exc}")
            continue
        if result.empty:
            print("(no rows returned)")
        else:
            print(result.head(MAX_ROWS).to_string(index=False))
            if len(result) > MAX_ROWS:
                print(f"... {len(result) - MAX_ROWS} more rows")
    conn.close()


if __name__ == "__main__":
    main()

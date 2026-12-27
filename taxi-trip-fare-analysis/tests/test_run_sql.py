"""Tests for the SQL runner helpers in src/run_sql.py.

Only string handling is tested here, so no database or CSV files are needed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from run_sql import get_description, split_statements


def test_split_statements_ignores_semicolons_in_comments():
    script = (
        "-- Q1: first question\n"
        "SELECT 1 AS a;\n"
        "-- Q2: second; the semicolon here is only a comment\n"
        "SELECT 2 AS b;\n"
    )
    statements = split_statements(script)

    assert len(statements) == 2
    assert statements[0] == "-- Q1: first question\nSELECT 1 AS a;"
    assert statements[1].startswith("-- Q2: second;")
    # A final statement without ';' must be reported, not silently dropped
    with pytest.raises(ValueError, match="missing"):
        split_statements("SELECT 1;\nSELECT 2")


def test_get_description_joins_comment_lines():
    statement = (
        "-- Q3: Which routes are frequent?\n"
        "-- Ignores the post-trip fare.\n"
        "SELECT 1;"
    )
    # Comment lines directly after the marker continue the question text
    assert get_description(statement) == (
        "Q3", "Which routes are frequent? Ignores the post-trip fare.")
    with pytest.raises(ValueError, match="Q<n>"):
        get_description("SELECT 1;")

"""Tests for the SYNTHETIC data generator (schema, row counts, value ranges, reproducibility)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

import data_generator as dg

BATCH_COLUMNS = [
    "batch_id", "production_date", "shift", "line", "machine_id", "operator_id",
    "supplier", "product_type", "units_inspected", "defects_count", "defect_rate",
    "temperature_c", "pressure_bar", "avg_diameter_mm",
]
DEFECT_COLUMNS = ["defect_id", "batch_id", "defect_type", "severity", "repair_cost_usd"]


@pytest.fixture(scope="module")
def tables():
    """Generate both tables once with the project seed (shared by the tests)."""
    rng = np.random.default_rng(dg.SEED)
    batches = dg.generate_batches(rng)
    defects = dg.generate_defects(batches, rng)
    return batches, defects


def test_batches_schema_and_row_count(tables):
    batches, _ = tables
    assert list(batches.columns) == BATCH_COLUMNS
    assert len(batches) == dg.N_BATCHES
    assert batches["batch_id"].is_unique
    assert not batches.isna().any().any()


def test_batches_value_ranges(tables):
    batches, _ = tables
    assert batches["units_inspected"].between(40, 60).all()
    assert (batches["defects_count"] >= 0).all()
    assert (batches["defects_count"] <= batches["units_inspected"]).all()
    assert batches["defect_rate"].between(0, 1).all()
    assert batches["temperature_c"].between(185, 215).all()
    assert batches["pressure_bar"].between(4.4, 5.6).all()
    assert batches["avg_diameter_mm"].between(24.9, 25.1).all()
    assert set(batches["shift"]) <= set(dg.SHIFTS)
    assert set(batches["supplier"]) <= set(dg.SUPPLIERS)


def test_machine_belongs_to_its_line(tables):
    batches, _ = tables
    for line, machines in dg.MACHINES_BY_LINE.items():
        assert set(batches.loc[batches["line"] == line, "machine_id"]) <= set(machines)


def test_defects_schema_and_consistency(tables):
    batches, defects = tables
    assert list(defects.columns) == DEFECT_COLUMNS
    assert len(defects) <= dg.MAX_ROWS
    assert len(defects) == batches["defects_count"].sum()
    assert defects["defect_id"].is_unique
    assert defects["batch_id"].isin(batches["batch_id"]).all()
    # Rows per batch must equal defects_count
    per_batch = defects.groupby("batch_id").size().reindex(batches["batch_id"], fill_value=0)
    assert (per_batch.to_numpy() == batches["defects_count"].to_numpy()).all()


def test_defect_value_ranges(tables):
    _, defects = tables
    assert defects["repair_cost_usd"].between(1.0, 500.0).all()
    assert set(defects["defect_type"]) <= set(dg.DEFECT_TYPES)
    assert set(defects["severity"]) <= set(dg.SEVERITIES)


def test_generator_is_reproducible():
    first = dg.generate_batches(np.random.default_rng(dg.SEED))
    second = dg.generate_batches(np.random.default_rng(dg.SEED))
    pd.testing.assert_frame_equal(first, second)

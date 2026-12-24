"""Tests for the SYNTHETIC data generator.

Tables are built in memory, so no files in data/ or figures/ are needed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from data_generator import N_TRIPS, SEED, make_trips, make_zones

TRIP_COLUMNS = [
    "trip_id", "pickup_datetime", "pickup_zone_id", "dropoff_zone_id",
    "passenger_count", "is_rainy", "trip_distance_km", "duration_min",
    "fare_amount", "payment_type", "tip_amount",
]


@pytest.fixture(scope="module")
def zones():
    return make_zones()


@pytest.fixture(scope="module")
def trips(zones):
    """The full trip table, generated once with the project seed."""
    return make_trips(np.random.default_rng(SEED), zones)


def test_tables_have_expected_structure(zones, trips):
    assert list(zones.columns) == [
        "zone_id", "zone_name", "zone_type", "x_km", "y_km"]
    assert len(zones) == 15
    assert zones["zone_id"].is_unique
    assert zones["zone_name"].is_unique

    assert list(trips.columns) == TRIP_COLUMNS
    assert len(trips) == N_TRIPS == 5000
    assert trips["trip_id"].tolist() == list(range(1, N_TRIPS + 1))
    assert trips["pickup_datetime"].is_monotonic_increasing
    assert not trips.isna().any().any()


def test_trip_values_are_within_documented_ranges(zones, trips):
    """Limits are the ones listed in data_description.md."""
    assert trips["pickup_datetime"].dt.year.eq(2025).all()
    assert trips["pickup_zone_id"].isin(zones["zone_id"]).all()
    assert trips["dropoff_zone_id"].isin(zones["zone_id"]).all()
    assert trips["passenger_count"].between(1, 4).all()
    assert trips["is_rainy"].isin([0, 1]).all()
    assert trips["trip_distance_km"].between(0.3, 60.0).all()
    assert trips["duration_min"].between(2.0, 180.0).all()
    assert trips["fare_amount"].between(5.0, 200.0).all()
    assert trips["payment_type"].isin(["card", "app", "cash"]).all()
    assert trips["tip_amount"].between(0.0, 70.0).all()
    assert trips.loc[trips["payment_type"] == "cash", "tip_amount"].eq(0).all()

    # Rain is decided per calendar day
    day = trips["pickup_datetime"].dt.date
    assert trips.groupby(day)["is_rainy"].nunique().eq(1).all()


def test_same_seed_reproduces_the_same_trips(zones):
    first = make_trips(np.random.default_rng(SEED), zones, n=300)
    second = make_trips(np.random.default_rng(SEED), zones, n=300)
    other = make_trips(np.random.default_rng(SEED + 1), zones, n=300)

    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(other)

"""Tests for feature preparation and metrics in src/utils.py.

All inputs are small hand-made tables with results that can be checked by hand.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import pytest

from utils import (FEATURE_COLUMNS, build_features, regression_metrics,
                   time_split)


@pytest.fixture
def zones():
    return pd.DataFrame({
        "zone_id": [1, 2, 3],
        "zone_type": ["downtown", "airport", "residential"],
        "x_km": [0.0, 3.0, 1.0],
        "y_km": [0.0, 4.0, 1.0],
    })


@pytest.fixture
def trips():
    """A Friday rush-hour, a Saturday evening and a Monday early-morning trip."""
    return pd.DataFrame({
        "pickup_datetime": pd.to_datetime([
            "2025-01-03 17:00:00", "2025-01-04 17:00:00",
            "2025-01-06 05:59:00"]),
        "pickup_zone_id": [1, 3, 3],
        "dropoff_zone_id": [2, 3, 1],
        "passenger_count": [1, 2, 3],
        "is_rainy": [0, 1, 0],
    })


def test_build_features_values(trips, zones):
    features = build_features(trips, zones)

    assert list(features.columns) == FEATURE_COLUMNS
    assert features["hour"].tolist() == [17, 17, 5]
    assert features["weekday"].tolist() == [4, 5, 0]
    assert features["straight_distance_km"].tolist() == pytest.approx(
        [5.0, 0.0, 2 ** 0.5])
    assert features["same_zone"].tolist() == [0, 1, 0]
    assert features["airport_route"].tolist() == [1, 0, 0]
    assert features["downtown_route"].tolist() == [1, 0, 1]
    assert features["is_weekend"].tolist() == [0, 1, 0]
    assert features["is_night"].tolist() == [0, 0, 1]
    assert features["is_rush_hour"].tolist() == [1, 0, 0]


def test_build_features_ignores_post_trip_values(trips, zones):
    with_outcomes = trips.assign(
        trip_distance_km=99.0, duration_min=99.0,
        fare_amount=99.0, tip_amount=9.0)

    pd.testing.assert_frame_equal(
        build_features(with_outcomes, zones), build_features(trips, zones))


def test_build_features_rejects_unknown_zone(trips, zones):
    trips.loc[0, "dropoff_zone_id"] = 99
    with pytest.raises(ValueError, match="Unknown zone ids"):
        build_features(trips, zones)


def test_time_split_puts_latest_rows_in_test():
    days = [7, 2, 10, 4, 1, 9, 3, 8, 6, 5]  # deliberately unordered
    table = pd.DataFrame({
        "pickup_datetime": pd.to_datetime([f"2025-03-{d:02d}" for d in days])})

    train, test = time_split(table, test_fraction=0.2)

    assert len(train) == 8
    assert test["pickup_datetime"].dt.day.tolist() == [9, 10]
    assert train["pickup_datetime"].max() < test["pickup_datetime"].min()
    with pytest.raises(ValueError):
        time_split(table, test_fraction=1.0)


def test_regression_metrics_match_hand_calculation():
    # Errors are 1, 0, -8 and 1; only the third is more than 20% off
    metrics = regression_metrics([10, 20, 30, 40], [11, 20, 22, 41])

    assert metrics["mae"] == pytest.approx(2.5)
    assert metrics["rmse"] == pytest.approx(16.5 ** 0.5)
    assert metrics["r2"] == pytest.approx(1 - 66 / 500)
    assert metrics["within_20_pct"] == pytest.approx(75.0)
    with pytest.raises(ValueError):
        regression_metrics([10, 20], [10])

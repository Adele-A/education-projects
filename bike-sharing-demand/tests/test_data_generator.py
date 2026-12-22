"""Tests for the SYNTHETIC data generator (src/data_generator.py).

The table is built in memory, so the tests neither read nor write data/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import pytest

from data_generator import (HOLIDAYS, N_DAYS, WEATHER_STATES,
                            generate_bike_rentals, season_from_month)

EXPECTED_COLUMNS = [
    "record_id", "datetime", "season", "month", "hour", "weekday",
    "is_weekend", "is_holiday", "working_day", "weather", "temperature_c",
    "feels_like_c", "humidity_pct", "wind_speed_kmh", "casual", "registered",
    "total_rentals",
]


@pytest.fixture(scope="module")
def rentals() -> pd.DataFrame:
    """Generate the dataset once and share it between the tests of this file."""
    return generate_bike_rentals()


def test_columns_row_count_and_hourly_timeline(rentals):
    """The table has the documented columns and one row per consecutive hour."""
    assert list(rentals.columns) == EXPECTED_COLUMNS
    assert len(rentals) == N_DAYS * 24 == 4800
    assert not rentals.isna().any().any()
    assert rentals["record_id"].tolist() == list(range(1, len(rentals) + 1))

    timestamps = pd.to_datetime(rentals["datetime"])
    assert timestamps.iloc[0] == pd.Timestamp("2023-04-01 00:00:00")
    assert (timestamps.diff().dropna() == pd.Timedelta(hours=1)).all()


def test_value_ranges_and_target_consistency(rentals):
    """Values stay inside the ranges given in data_description.md."""
    assert rentals["hour"].between(0, 23).all()
    assert rentals["month"].between(4, 10).all()
    assert rentals["temperature_c"].between(-5, 38).all()
    assert rentals["feels_like_c"].between(-15, 45).all()
    assert rentals["humidity_pct"].between(20, 100).all()
    assert rentals["wind_speed_kmh"].between(0, 60).all()
    assert set(rentals["weather"]) <= set(WEATHER_STATES)
    assert (rentals[["casual", "registered", "total_rentals"]] >= 0).all().all()
    assert (rentals["casual"] + rentals["registered"]
            == rentals["total_rentals"]).all()


def test_calendar_features_match_timestamps(rentals):
    """Calendar columns agree with the timestamp and with each other."""
    timestamps = pd.to_datetime(rentals["datetime"])
    assert (rentals["hour"] == timestamps.dt.hour).all()
    assert (rentals["month"] == timestamps.dt.month).all()
    assert (rentals["weekday"] == timestamps.dt.day_name()).all()
    assert (rentals["season"] == rentals["month"].map(season_from_month)).all()
    assert (rentals["is_weekend"] == (timestamps.dt.dayofweek >= 5)).all()

    holiday_dates = set(timestamps[rentals["is_holiday"] == 1].dt.date)
    assert holiday_dates == set(HOLIDAYS)

    expected_working = (rentals["is_weekend"] == 0) & (rentals["is_holiday"] == 0)
    assert (rentals["working_day"] == expected_working).all()


def test_generation_is_reproducible(rentals):
    """The fixed seed gives an identical table on every call."""
    pd.testing.assert_frame_equal(rentals, generate_bike_rentals())

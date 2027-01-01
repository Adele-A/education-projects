"""Tests for the SYNTHETIC data generator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import pytest

from data_generator import CHANNELS, MAX_ROWS, MAX_TOUCHES, N_USERS, generate_data

# Limits documented in data_description.md, written out so that a change in the
# generator that breaks the documentation is caught
COST_RANGES = {
    "paid_search": (2.00, 3.00),
    "social": (0.96, 1.44),
    "display": (0.48, 0.72),
    "referral": (0.40, 0.60),
    "email": (0.08, 0.12),
    "organic_search": (0.00, 0.00),
}


@pytest.fixture(scope="module")
def data():
    """Generate the tables once, in memory, for all tests in this file."""
    return generate_data()


def test_columns_row_counts_and_keys(data):
    touchpoints, conversions = data

    assert list(touchpoints.columns) == [
        "touchpoint_id", "user_id", "timestamp", "channel", "cost"
    ]
    assert list(conversions.columns) == [
        "conversion_id", "user_id", "conversion_timestamp", "revenue"
    ]
    assert not touchpoints.isna().any().any()
    assert not conversions.isna().any().any()

    assert N_USERS <= len(touchpoints) <= MAX_ROWS
    assert 0 < len(conversions) < N_USERS
    assert set(touchpoints["user_id"]) == set(range(1, N_USERS + 1))
    assert touchpoints.groupby("user_id").size().between(1, MAX_TOUCHES).all()

    assert touchpoints["touchpoint_id"].tolist() == list(range(1, len(touchpoints) + 1))
    assert conversions["conversion_id"].tolist() == list(range(1, len(conversions) + 1))
    assert conversions["user_id"].is_unique
    assert conversions["user_id"].isin(touchpoints["user_id"]).all()


def test_values_are_within_documented_ranges(data):
    touchpoints, conversions = data

    assert set(touchpoints["channel"]) == set(CHANNELS)
    for channel, costs in touchpoints.groupby("channel")["cost"]:
        low, high = COST_RANGES[channel]
        assert costs.between(low, high).all(), channel
    assert conversions["revenue"].between(20, 500).all()

    assert touchpoints["timestamp"].min() >= pd.Timestamp("2025-01-01")
    assert touchpoints["timestamp"].max() < pd.Timestamp("2025-06-10")
    assert conversions["conversion_timestamp"].max() < pd.Timestamp("2025-06-17")

    # Each conversion follows the user's last touch by 5 minutes to 7 days
    last_touch = touchpoints.groupby("user_id")["timestamp"].max()
    delay = conversions["conversion_timestamp"] - conversions["user_id"].map(last_touch)
    assert delay.between(pd.Timedelta(minutes=5), pd.Timedelta(days=7)).all()


def test_same_seed_gives_same_data(data):
    again = generate_data()

    pd.testing.assert_frame_equal(data[0], again[0])
    pd.testing.assert_frame_equal(data[1], again[1])
    assert not generate_data(seed=7)[0].equals(data[0])

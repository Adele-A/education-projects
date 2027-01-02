"""Tests for the attribution logic in src/utils.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from data_generator import CHANNELS, generate_data
from utils import (
    MODELS,
    add_attribution_weights,
    bootstrap_intervals,
    credit_matrices,
    prepare_conversion_paths,
    safe_divide,
    share_shifted,
    summarize_attribution,
)


@pytest.fixture
def small_data():
    """Three hand-made journeys with results that are easy to work out.

    User 1: social, email, email, conversion (90 USD), then a late display touch.
    User 2: organic_search, conversion (30 USD).
    User 3: paid_search, no conversion.
    """
    touchpoints = pd.DataFrame(
        {
            "touchpoint_id": [1, 2, 3, 4, 5, 6],
            "user_id": [1, 1, 1, 1, 2, 3],
            "timestamp": pd.to_datetime(
                [
                    "2025-01-01", "2025-01-02", "2025-01-03",
                    "2025-01-10", "2025-01-01", "2025-01-01",
                ]
            ),
            "channel": ["social", "email", "email", "display", "organic_search", "paid_search"],
            "cost": [1.0, 0.1, 0.1, 0.5, 0.0, 2.0],
        }
    )
    conversions = pd.DataFrame(
        {
            "conversion_id": [1, 2],
            "user_id": [1, 2],
            "conversion_timestamp": pd.to_datetime(["2025-01-04", "2025-01-02"]),
            "revenue": [90.0, 30.0],
        }
    )
    # Reverse the rows: the result must depend on timestamps, not on row order
    return touchpoints.iloc[::-1], conversions


def test_models_split_credit_as_expected(small_data):
    summary = summarize_attribution(credit_matrices(*small_data, CHANNELS), CHANNELS)
    revenue = summary.pivot(index="channel", columns="model", values="revenue")
    conversions = summary.pivot(index="channel", columns="model", values="conversions")

    # Columns: first_touch, last_touch, linear. The late display touch gets nothing.
    expected = {
        "social": (90, 0, 30),
        "email": (0, 90, 60),
        "organic_search": (30, 30, 30),
        "display": (0, 0, 0),
        "paid_search": (0, 0, 0),
        "referral": (0, 0, 0),
    }
    for channel, values in expected.items():
        assert revenue.loc[channel, list(MODELS)].tolist() == pytest.approx(values), channel
    assert conversions.loc["email", "linear"] == pytest.approx(2 / 3)
    assert conversions.loc["social", "linear"] == pytest.approx(1 / 3)


def test_cost_metrics_and_undefined_values(small_data):
    summary = summarize_attribution(credit_matrices(*small_data, CHANNELS), CHANNELS)
    linear = summary[summary["model"] == "linear"].set_index("channel")

    # Cost includes the late touch and the user who did not convert
    assert linear.loc["display", "cost"] == pytest.approx(0.5)
    assert linear.loc["paid_search", "cost"] == pytest.approx(2.0)

    assert linear.loc["social", "roas"] == pytest.approx(30.0)
    assert linear.loc["social", "cost_per_conversion"] == pytest.approx(3.0)
    assert linear.loc["display", "roas"] == 0
    assert np.isnan(linear.loc["display", "cost_per_conversion"])  # no conversions
    assert np.isnan(linear.loc["organic_search", "roas"])  # no cost
    assert np.isnan(linear.loc["organic_search", "cost_per_conversion"])


def test_invalid_input_raises(small_data):
    touchpoints, conversions = small_data

    too_early = conversions.assign(conversion_timestamp=pd.Timestamp("2024-12-31"))
    with pytest.raises(ValueError, match="no earlier touchpoint"):
        prepare_conversion_paths(touchpoints, too_early)

    with pytest.raises(ValueError, match="Unknown channel"):
        credit_matrices(touchpoints.assign(channel="radio"), conversions, CHANNELS)


def test_attribution_weights_sum_to_one_per_conversion(small_data):
    weighted = add_attribution_weights(prepare_conversion_paths(*small_data))

    # Each converting user's weights add up to 1 under every model
    per_user = weighted.groupby("user_id")[list(MODELS)].sum()
    assert per_user.loc[1].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert per_user.loc[2].tolist() == pytest.approx([1.0, 1.0, 1.0])
    # User 3 never converted, so has no paths and no weights
    assert set(weighted["user_id"]) == {1, 2}


def test_safe_divide_gives_nan_for_non_positive_denominator():
    result = safe_divide(np.array([4.0, 4.0, 4.0, 0.0]), np.array([2.0, 0.0, -1.0, 5.0]))

    assert result[0] == pytest.approx(2.0)
    assert np.isnan(result[1])  # zero denominator
    assert np.isnan(result[2])  # negative denominator
    assert result[3] == pytest.approx(0.0)


def test_every_model_keeps_the_totals():
    touchpoints, conversions = generate_data()
    summary = summarize_attribution(
        credit_matrices(touchpoints, conversions, CHANNELS), CHANNELS
    )
    totals = summary.groupby("model")[["conversions", "revenue", "revenue_share", "cost"]].sum()

    assert set(totals.index) == set(MODELS)
    for model in MODELS:
        assert totals.loc[model, "conversions"] == pytest.approx(len(conversions))
        assert totals.loc[model, "revenue"] == pytest.approx(conversions["revenue"].sum())
        assert totals.loc[model, "revenue_share"] == pytest.approx(1.0)
        assert totals.loc[model, "cost"] == pytest.approx(touchpoints["cost"].sum())


def test_bootstrap_and_share_shifted(small_data):
    matrices = credit_matrices(*generate_data(), CHANNELS)
    intervals, gaps = bootstrap_intervals(matrices, CHANNELS, n_resamples=100, seed=1)
    repeated, _ = bootstrap_intervals(matrices, CHANNELS, n_resamples=100, seed=1)

    pd.testing.assert_frame_equal(intervals, repeated)
    assert len(intervals) == len(MODELS) * len(CHANNELS)
    assert (intervals["revenue_share_low"] <= intervals["revenue_share_high"]).all()
    paid = intervals.dropna(subset=["roas_low", "roas_high"])
    assert (paid["roas_low"] <= paid["roas_high"]).all()
    assert (gaps["low"] <= gaps["high"]).all()
    assert gaps["last_minus_first"].sum() == pytest.approx(0.0, abs=1e-9)

    # On the hand-made data, first and last touch differ by 90 of 120 USD
    summary = summarize_attribution(credit_matrices(*small_data, CHANNELS), CHANNELS)
    shares = summary.pivot(index="channel", columns="model", values="revenue_share")
    assert share_shifted(shares["first_touch"], shares["last_touch"]) == pytest.approx(0.75)
    assert share_shifted(shares["linear"], shares["linear"]) == 0

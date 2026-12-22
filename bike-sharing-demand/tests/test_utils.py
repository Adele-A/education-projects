"""Tests for the helper functions in src/utils.py.

Small hand-made tables are used, so expected values can be checked by hand.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from utils import (build_features, fit_profile_baseline,
                   predict_profile_baseline, regression_metrics,
                   time_based_split)


def make_hourly_table(n_days: int = 10) -> pd.DataFrame:
    """Build a tiny hourly table with the raw columns used as features."""
    timestamps = pd.date_range("2023-04-01", periods=n_days * 24, freq="h")
    is_weekend = (timestamps.dayofweek >= 5).astype(int)
    return pd.DataFrame({
        "datetime": timestamps,
        "month": timestamps.month,
        "hour": timestamps.hour,
        "is_weekend": is_weekend,
        "is_holiday": 0,
        "working_day": 1 - is_weekend,
        "weather": "clear",
        "temperature_c": 20.0,
        "feels_like_c": 19.0,
        "humidity_pct": 50,
        "wind_speed_kmh": 10.0,
    })


def test_time_based_split_keeps_whole_days_in_order():
    """The test set is the most recent days and shares none with training."""
    df = make_hourly_table(n_days=10)
    train, test = time_based_split(df, test_fraction=0.2)

    assert len(train) == 8 * 24
    assert len(test) == 2 * 24
    assert train["datetime"].max() < test["datetime"].min()
    assert test["datetime"].min() == pd.Timestamp("2023-04-09 00:00:00")

    for bad_fraction in (0, 1, -0.1, 1.5):
        with pytest.raises(ValueError):
            time_based_split(df, test_fraction=bad_fraction)


def test_build_features_columns_and_trend_origin():
    """Train and test get the same columns and a shared trend origin."""
    df = make_hourly_table(n_days=10)
    df.loc[df.index[-1], "weather"] = "heavy_rain"  # category only in test
    train, test = time_based_split(df, test_fraction=0.2)
    origin = df["datetime"].min()

    x_train = build_features(train, hour_dummies=True, origin=origin)
    x_test = build_features(test, hour_dummies=True, origin=origin)

    assert list(x_train.columns) == list(x_test.columns)
    assert "hour" not in x_train.columns
    assert [c for c in x_train.columns if c.startswith("hour_")] == [
        f"hour_{h}" for h in range(1, 24)]
    assert x_test.index.equals(test.index)
    assert x_test["day_index"].iloc[0] == 8
    assert x_test["weather_heavy_rain"].sum() == 1
    assert x_train["weather_heavy_rain"].sum() == 0
    assert (x_train["feels_like_sq"] == 361.0).all()
    assert "hour" in build_features(train, origin=origin).columns


def test_profile_baseline_means_and_fallback():
    """The baseline predicts cell means and falls back for unseen cells."""
    train = pd.DataFrame({"working_day": [1, 1, 0],
                          "hour": [8, 8, 8],
                          "total_rentals": [10, 20, 4]})
    new = pd.DataFrame({"working_day": [1, 0, 1], "hour": [8, 8, 3]})

    pred = predict_profile_baseline(fit_profile_baseline(train), new)

    # The unseen cell gets the mean of the two cell means: (15 + 4) / 2
    np.testing.assert_allclose(pred, [15.0, 4.0, 9.5])


def test_regression_metrics_known_values_and_bad_input():
    """MAE, RMSE and R^2 match a hand calculation."""
    metrics = regression_metrics([1, 2, 3, 4], [1, 2, 3, 6])

    assert metrics["mae"] == pytest.approx(0.5)
    assert metrics["rmse"] == pytest.approx(1.0)
    assert metrics["r2"] == pytest.approx(0.2)

    with pytest.raises(ValueError):
        regression_metrics([1, 2], [1])
    with pytest.raises(ValueError):
        regression_metrics([], [])

"""Tests for the feature preparation and metric functions in src/utils.py.

All inputs are small hand-made tables with results that can be checked by hand.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from utils import build_features, gini_coefficient, quantile_summary


def example_policies() -> pd.DataFrame:
    """Two policies: one at all reference levels and one that differs."""
    return pd.DataFrame(
        {
            "age_band": ["40-49", "18-24"],
            "region": ["suburban", "urban"],
            "vehicle_type": ["sedan", "sports"],
            "years_licensed": [2, 1],
            "annual_mileage": [12000, 24000],
            "vehicle_value": [20000, 10000],
            "vehicle_age": [5, 0],
            "prior_claims": [0, 2],
        }
    )


def test_build_features_encodes_levels_and_transforms():
    features = build_features(example_policies())
    reference, other = features.iloc[0], features.iloc[1]

    dummies = [name for name in features.columns if ": " in name]
    assert (reference[dummies] == 0).all()
    active = {name for name in dummies if other[name] == 1}
    assert active == {"age_band: 18-24", "region: urban", "vehicle_type: sports"}

    assert features["const"].tolist() == [1.0, 1.0]
    # Fewer than 2 licensed years counts as a new driver; exactly 2 does not
    assert features["new_driver"].tolist() == [0.0, 1.0]
    np.testing.assert_allclose(features["log_mileage"], [0.0, np.log(2)])
    np.testing.assert_allclose(features["log_vehicle_value"], [0.0, np.log(0.5)])
    assert features["vehicle_age"].tolist() == [5.0, 0.0]
    assert features["prior_claims"].tolist() == [0.0, 2.0]


def test_build_features_rejects_unknown_category():
    policies = example_policies()
    policies.loc[0, "region"] = "coastal"

    with pytest.raises(ValueError, match="region"):
        build_features(policies)


def test_gini_coefficient_reflects_ordering():
    cost = np.array([0.0, 10.0])
    exposure = np.array([1.0, 1.0])

    # All cost on the high-score policy, then the same with the order reversed
    assert gini_coefficient(cost, np.array([1, 2]), exposure) == pytest.approx(0.5)
    assert gini_coefficient(cost, np.array([2, 1]), exposure) == pytest.approx(-0.5)
    # Equal cost per unit of exposure leaves nothing to separate
    equal_cost = np.array([5.0, 5.0])
    assert gini_coefficient(equal_cost, np.array([1, 2]), exposure) == pytest.approx(0.0)


def test_quantile_summary_groups_and_ratios():
    table = pd.DataFrame(
        {
            "score": np.arange(10),
            "claim_cost": np.arange(10) * 100.0,
            "expected_cost": 100.0,
            "earned_premium": 200.0,
            "exposure_years": 0.5,
        }
    )

    summary = quantile_summary(table, "score", n_groups=5)

    assert summary["policies"].tolist() == [2, 2, 2, 2, 2]
    assert summary["claim_cost"].tolist() == [100.0, 500.0, 900.0, 1300.0, 1700.0]
    assert summary["actual_per_year"].iloc[0] == pytest.approx(100.0)
    assert summary["expected_per_year"].iloc[0] == pytest.approx(200.0)
    assert summary["loss_ratio"].iloc[-1] == pytest.approx(4.25)

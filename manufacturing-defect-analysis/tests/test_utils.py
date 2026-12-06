"""Tests for the helper functions in src/utils.py (small hand-made inputs, no files or figures)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from utils import (
    expand_to_weighted_rows,
    group_rate_test,
    individuals_chart,
    p_chart_frame,
    p_chart_limits,
    pareto_table,
    prepare_features,
    run_rule_signals,
    summarize_signals,
)


def test_p_chart_limits_are_clipped_and_narrow_with_larger_subgroups():
    lcl, ucl = p_chart_limits(np.array([50, 500]), p_bar=0.02)
    assert (lcl >= 0).all() and (ucl <= 1).all()
    # The larger subgroup has tighter limits
    assert (ucl[1] - lcl[1]) < (ucl[0] - lcl[0])
    # Small p and small n: the lower limit is clipped at zero
    assert lcl[0] == 0.0


def test_run_rule_flags_only_after_run_length():
    flags = run_rule_signals(np.ones(10), center=0.0, run_length=8)
    assert flags.sum() == 3
    assert not flags[:7].any() and flags[7:].all()
    # A run of 7 followed by a switch of side never triggers
    short = run_rule_signals(np.r_[np.ones(7), -np.ones(7)], center=0.0, run_length=8)
    assert not short.any()


def test_individuals_chart_flags_point_beyond_limits():
    baseline = np.tile([10.0, 10.2], 10)  # 20 points, mean 10.1, no runs
    values = np.r_[baseline, 12.0]
    dates = pd.date_range("2025-01-01", periods=len(values))
    chart = individuals_chart(dates, pd.Series(values), baseline_n=20)
    assert chart["center"].iloc[0] == pytest.approx(10.1)
    assert chart["sigma_hat"].iloc[0] == pytest.approx(0.2 / 1.128)
    assert chart["signal"].iloc[-1]
    assert not chart["signal"].iloc[:20].any()

    summary = summarize_signals(chart, baseline_n=20)
    assert summary["baseline_signals"] == 0
    assert summary["monitoring_signals"] == 1
    assert summary["first_monitoring_signal_date"] == str(dates[-1].date())


def test_p_chart_frame_validates_baseline():
    daily = pd.DataFrame(
        {"date": pd.date_range("2025-01-01", periods=5), "defects": [1, 2, 1, 0, 3], "units": [400] * 5}
    )
    daily["rate"] = daily["defects"] / daily["units"]
    with pytest.raises(ValueError):
        p_chart_frame(daily, 0)
    chart, p_bar = p_chart_frame(daily, 3)
    assert p_bar == pytest.approx(4 / 1200)
    assert len(chart) == 5


def test_pareto_table_sorted_with_cumulative_share_ending_at_one():
    defects = pd.DataFrame(
        {
            "defect_type": ["A", "B", "B", "C", "C", "C"],
            "repair_cost_usd": [100.0, 10.0, 10.0, 5.0, 5.0, 5.0],
        }
    )
    by_count = pareto_table(defects)
    assert list(by_count.index) == ["C", "B", "A"]
    assert by_count["cumulative_share"].iloc[-1] == pytest.approx(1.0)
    by_cost = pareto_table(defects, "repair_cost_usd")
    assert by_cost.index[0] == "A"
    assert by_cost["share"].sum() == pytest.approx(1.0)


def test_group_rate_test_equal_rates_gives_no_difference():
    batches = pd.DataFrame(
        {
            "grp": ["a", "b"],
            "defects_count": [10, 10],
            "units_inspected": [100, 100],
        }
    )
    result = group_rate_test(batches, "grp")
    assert result["levels"] == 2 and result["dof"] == 1
    assert result["chi2"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0)


def test_expand_to_weighted_rows_preserves_counts():
    features = pd.DataFrame({"x": [1.0, 2.0]})
    x_rows, y, w = expand_to_weighted_rows(features, np.array([0, 2]), np.array([5, 5]))
    assert w.sum() == 10  # total units; the zero-weight row is dropped
    assert (w * y).sum() == 2  # total defects
    assert len(x_rows) == len(y) == len(w) == 3


def test_prepare_features_centres_numeric_and_encodes_categories():
    batches = pd.DataFrame(
        {
            "temperature_c": [200.0, 203.0],
            "pressure_bar": [5.0, 5.1],
            "avg_diameter_mm": [25.0, 25.02],
            "machine_id": ["M01", "M02"],
            "shift": ["Morning", "Night"],
            "supplier": ["Supplier_X", "Supplier_Z"],
            "operator_id": ["OP01", "OP02"],
            "product_type": ["Type_A", "Type_B"],
        }
    )
    features = prepare_features(batches)
    assert features["temp_excess_c"].tolist() == pytest.approx([0.0, 3.0])
    assert features["pressure_dev_0p1bar"].tolist() == pytest.approx([0.0, 1.0])
    assert features["diameter_dev_0p01mm"].tolist() == pytest.approx([0.0, 2.0])
    assert "machine_id_M02" in features.columns and "machine_id_M01" not in features.columns
    assert not features.isna().any().any()
    assert all(dtype == float for dtype in features.dtypes)

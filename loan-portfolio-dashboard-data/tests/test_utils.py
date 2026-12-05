"""Tests for the KPI helpers in src/utils.py, using tiny hand-made tables.

All data here is SYNTHETIC and built inline, so expected values can be
verified by hand. No files from data/ or figures/ are used.

Run from the project root:
    python -m pytest -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import utils  # noqa: E402


@pytest.fixture
def asof():
    """Four active loans at the as-of date (total balance 300)."""
    return pd.DataFrame({
        "loan_id": ["L1", "L2", "L3", "L4"],
        "dpd_bucket": ["Current", "Current", "30-59", "90+"],
        "balance": [100.0, 100.0, 50.0, 50.0],
        "region": ["North", "North", "South", "South"],
    })


def test_bucket_mix_share_30p_and_hhi(asof):
    mix = utils.bucket_mix(asof)
    assert list(mix.index) == utils.DPD_ORDER
    assert mix["balance_share_pct"].sum() == pytest.approx(100.0)
    assert mix.loc["Current", "loans"] == 2
    assert mix.loc["Current", "balance_share_pct"] == pytest.approx(200 / 3)
    assert mix.loc["60-89", "balance"] == 0

    # 30-59 (50) + 90+ (50) out of 300
    assert utils.share_30p(asof) == pytest.approx(100 / 3)

    assert utils.herfindahl_index([50, 50]) == pytest.approx(5000.0)
    assert utils.herfindahl_index([100, np.nan]) == pytest.approx(10000.0)


def test_exposure_by_dimension(asof):
    out = utils.exposure_by(asof, "region", order=["South", "North"])
    assert list(out.index) == ["South", "North"]
    assert out.loc["North", "balance"] == pytest.approx(200.0)
    assert out.loc["North", "balance_share_pct"] == pytest.approx(200 / 3)
    assert out.loc["North", "share_30p_pct"] == pytest.approx(0.0)
    # South loans are 30-59 and 90+, so all of its balance is 30+ DPD
    assert out.loc["South", "share_30p_pct"] == pytest.approx(100.0)
    assert out["balance_share_pct"].sum() == pytest.approx(100.0)


def test_transition_pairs_and_roll_rates():
    snaps = pd.DataFrame({
        "loan_id": ["A", "A", "A", "A", "B", "B"],
        "months_on_book": [1, 2, 3, 4, 1, 2],
        "balance": [100.0, 100.0, 90.0, 0.0, 100.0, 100.0],
        "dpd_bucket": ["Current", "1-29", "Current", "Current", "Current", "90+"],
        "status": ["active", "active", "active", "paid_off", "active", "charged_off"],
    })
    loans = pd.DataFrame({"loan_id": ["A", "B"], "risk_grade": ["A", "E"]})

    pairs = utils.transition_pairs(snaps)
    # Terminal rows are never a 'from' state, so 4 pairs remain
    assert len(pairs) == 4
    assert set(pairs["to_state"]) == {"1-29", "Current", "Paid-off", "Charged-off"}

    pct = utils.roll_rate_matrix(pairs)
    counts = utils.roll_rate_matrix(pairs, as_counts=True)
    assert list(pct.columns) == utils.TRANSITION_STATES
    assert counts.loc["Current"].sum() == 3
    assert pct.loc["Current", "1-29"] == pytest.approx(100 / 3)
    assert pct.loc["Current", "Paid-off"] == pytest.approx(100 / 3)
    assert pct.loc["1-29", "Current"] == pytest.approx(100.0)
    assert pct.loc["30-59"].isna().all()  # no observations in this bucket

    by_grade = utils.current_to_delinquent_by_grade(pairs, loans)
    assert by_grade.loc["A", "loan_months"] == 2
    assert by_grade.loc["A", "roll_rate_pct"] == pytest.approx(50.0)
    assert by_grade.loc["E", "roll_rate_pct"] == pytest.approx(0.0)


def test_vintage_grid_and_charge_off_rate():
    as_of = pd.Timestamp("2025-03-31")
    loans = pd.DataFrame({
        "loan_id": ["L1", "L2", "L3"],
        "origination_date": pd.to_datetime(["2025-01-15", "2025-01-20", "2025-02-10"]),
        "principal": [1000, 1000, 1000],
    })
    snaps = pd.DataFrame({
        "loan_id": ["L1", "L1", "L2", "L3"],
        "months_on_book": [1, 2, 1, 1],
        "balance": [900.0, 800.0, 500.0, 950.0],
        "dpd_bucket": ["Current", "60-89", "90+", "Current"],
        "status": ["active", "active", "charged_off", "active"],
    })

    grid = utils.loan_month_grid(snaps, loans, as_of)
    # L1 and L2 can be observed 2 months, L3 only 1 month
    assert len(grid) == 5
    assert grid["max_mob"].min() == 1
    # L2 was charged off at month 1 and is carried forward as bad at month 2
    l2 = grid[grid["loan_id"] == "L2"].sort_values("months_on_book")
    assert l2["bad"].tolist() == [1, 1]

    rates, counts = utils.vintage_curves(grid, min_loans=1)
    assert rates.loc[1, "2025Q1"] == pytest.approx(100 / 3)
    assert rates.loc[2, "2025Q1"] == pytest.approx(100.0)
    assert counts.loc[2, "2025Q1"] == 2

    # With a higher threshold the thin cell (2 loans) is hidden
    masked, _ = utils.vintage_curves(grid, min_loans=3)
    assert np.isnan(masked.loc[2, "2025Q1"])
    assert masked.loc[1, "2025Q1"] == pytest.approx(100 / 3)

    # Charged-off balance 500 out of 3000 originated principal
    assert utils.cumulative_charge_off_rate(snaps, loans) == pytest.approx(100 * 500 / 3000)

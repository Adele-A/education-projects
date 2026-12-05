"""Tests for the synthetic data generator (columns, row counts, value ranges).

All data is SYNTHETIC. The tests regenerate the tables in memory with the fixed
seed and never read or write files in data/ or figures/.

Run from the project root:
    python -m pytest -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import data_generator as dg  # noqa: E402


@pytest.fixture(scope="module")
def tables():
    """Generate customers, loans and snapshots once for the whole module."""
    rng = np.random.default_rng(dg.SEED)
    customers = dg.generate_customers(rng)
    loans = dg.generate_loans(rng, customers)
    snaps = dg.generate_snapshots(rng, loans)
    return customers, loans, snaps


def test_table_columns_and_row_counts(tables):
    customers, loans, snaps = tables
    assert list(customers.columns) == [
        "customer_id", "age", "region", "employment_status",
        "annual_income", "credit_score", "credit_segment"]
    assert list(loans.columns) == [
        "loan_id", "customer_id", "origination_date", "product_type", "principal",
        "interest_rate", "term_months", "risk_grade", "monthly_payment"]
    assert list(snaps.columns) == [
        "loan_id", "snapshot_date", "months_on_book", "balance", "dpd_bucket", "status"]

    assert len(customers) == dg.N_CUSTOMERS
    assert len(loans) == dg.N_LOANS
    assert 0 < len(snaps) <= dg.MAX_ROWS_PER_TABLE

    # Keys are unique and every loan points to an existing customer
    assert customers["customer_id"].is_unique
    assert loans["loan_id"].is_unique
    assert loans["customer_id"].is_unique
    assert loans["customer_id"].isin(customers["customer_id"]).all()


def test_customer_and_loan_value_ranges(tables):
    customers, loans, _ = tables

    assert customers["age"].between(21, 70).all()
    assert customers["credit_score"].between(450, 850).all()
    assert customers["annual_income"].between(18000, 250000).all()
    assert set(customers["region"]) <= set(dg.REGIONS)
    assert set(customers["employment_status"]) <= set(dg.EMPLOYMENT)
    # Segment must follow the credit score rule
    expected_segment = customers["credit_score"].apply(dg.credit_segment)
    assert (customers["credit_segment"] == expected_segment).all()

    assert loans["interest_rate"].between(5.0, 30.0).all()
    assert (loans["monthly_payment"] > 0).all()
    assert set(loans["risk_grade"]) <= set(dg.BASE_RATE)
    orig = pd.to_datetime(loans["origination_date"])
    assert orig.min() >= pd.Timestamp("2024-09-01")
    assert orig.max() <= pd.Timestamp("2025-06-28")

    # Principal range and terms depend on the product
    for product, params in dg.PRODUCTS.items():
        sub = loans[loans["product_type"] == product]
        lo, hi = params["principal"]
        assert sub["principal"].between(lo, hi).all()
        assert (sub["principal"] % 100 == 0).all()
        assert set(sub["term_months"]) <= set(params["terms"])

    # Risk grade must follow the credit score of the borrower
    merged = loans.merge(customers[["customer_id", "credit_score"]], on="customer_id")
    assert (merged["risk_grade"] == merged["credit_score"].apply(dg.risk_grade)).all()


def test_snapshot_consistency(tables):
    _, loans, snaps = tables

    assert snaps["loan_id"].isin(loans["loan_id"]).all()
    assert not snaps.duplicated(["loan_id", "snapshot_date"]).any()
    assert (snaps["balance"] >= 0).all()
    assert snaps["months_on_book"].between(1, 16).all()
    assert pd.to_datetime(snaps["snapshot_date"]).max() <= dg.AS_OF_DATE
    assert set(snaps["dpd_bucket"]) <= set(dg.DPD_LABELS)
    assert set(snaps["status"]) <= {"active", "paid_off", "charged_off"}

    # Terminal rows have fixed bucket and balance rules
    charged = snaps[snaps["status"] == "charged_off"]
    assert (charged["dpd_bucket"] == "90+").all()
    paid = snaps[snaps["status"] == "paid_off"]
    assert (paid["dpd_bucket"] == "Current").all()
    assert (paid["balance"] == 0).all()

    # A paid-off or charged-off row is always the last row of its loan
    ordered = snaps.sort_values(["loan_id", "months_on_book"])
    is_last = ~ordered["loan_id"].duplicated(keep="last")
    assert (ordered.loc[~is_last, "status"] == "active").all()


def test_generation_is_reproducible():
    """The same seed must give identical customers and loans."""
    def build():
        rng = np.random.default_rng(dg.SEED)
        customers = dg.generate_customers(rng)
        return customers, dg.generate_loans(rng, customers)

    c1, l1 = build()
    c2, l2 = build()
    pd.testing.assert_frame_equal(c1, c2)
    pd.testing.assert_frame_equal(l1, l2)

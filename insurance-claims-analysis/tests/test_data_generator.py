"""Tests for the SYNTHETIC data generator.

The tables are generated in memory, so the tests need no files in data/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

import data_generator as gen

POLICY_COLUMNS = [
    "policy_id",
    "driver_age",
    "years_licensed",
    "region",
    "vehicle_type",
    "vehicle_age",
    "vehicle_value",
    "annual_mileage",
    "prior_claims",
    "start_date",
    "end_date",
    "exposure_years",
    "annual_premium",
]
CLAIM_COLUMNS = ["claim_id", "policy_id", "claim_date", "claim_type", "claim_amount"]


def make_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate both tables in the same way as the script does."""
    rng = np.random.default_rng(gen.SEED)
    policies = gen.generate_policies(rng)
    claims = gen.generate_claims(policies, rng)
    return policies, claims


@pytest.fixture(scope="module")
def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate the data once for all tests in this file."""
    return make_tables()


def test_columns_row_counts_and_keys(tables):
    policies, claims = tables

    assert list(policies.columns) == POLICY_COLUMNS
    assert list(claims.columns) == CLAIM_COLUMNS
    assert len(policies) == gen.N_POLICIES
    # Claims are rare events: there are some, but fewer than policies
    assert 0 < len(claims) < len(policies)
    assert policies["policy_id"].is_unique
    assert claims["claim_id"].is_unique
    assert claims["policy_id"].isin(policies["policy_id"]).all()
    assert not policies.isna().any().any()
    assert not claims.isna().any().any()


def test_policy_value_ranges(tables):
    policies, _ = tables

    # Bounds (inclusive) as documented in data_description.md
    ranges = {
        "driver_age": (18, 85),
        "vehicle_age": (0, 20),
        "vehicle_value": (3000, 90000),
        "annual_mileage": (2000, 50000),
        "prior_claims": (0, 4),
        "annual_premium": (200, 3000),
    }
    for column, (low, high) in ranges.items():
        assert policies[column].between(low, high).all(), column

    assert policies["years_licensed"].between(0, policies["driver_age"] - 18).all()
    assert set(policies["region"]) <= set(gen.REGIONS)
    assert set(policies["vehicle_type"]) <= set(gen.VEHICLE_TYPES)

    assert (policies["start_date"] >= pd.Timestamp("2024-01-01")).all()
    assert (policies["end_date"] <= pd.Timestamp("2024-12-31")).all()
    covered_days = (policies["end_date"] - policies["start_date"]).dt.days + 1
    assert (covered_days >= 30).all()
    # Exposure is stored with four decimals
    np.testing.assert_allclose(
        policies["exposure_years"], covered_days / gen.DAYS_IN_YEAR, atol=5e-5
    )


def test_claims_are_consistent_with_policies(tables):
    policies, claims = tables
    merged = claims.merge(policies, on="policy_id", how="left")

    assert merged["claim_date"].between(merged["start_date"], merged["end_date"]).all()
    assert set(claims["claim_type"]) <= set(gen.CLAIM_TYPES)
    assert claims["claim_amount"].between(gen.MIN_CLAIM, gen.MAX_CLAIM).all()

    # Own-damage claims cannot cost more than the vehicle is worth
    own_damage = merged[merged["claim_type"].isin(["collision", "theft", "weather"])]
    assert (own_damage["claim_amount"] <= own_damage["vehicle_value"]).all()


def test_generation_is_reproducible(tables):
    policies, claims = tables
    policies_again, claims_again = make_tables()

    pd.testing.assert_frame_equal(policies, policies_again)
    pd.testing.assert_frame_equal(claims, claims_again)

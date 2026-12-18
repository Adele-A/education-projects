"""Tests for the synthetic data generator (src/data_generator.py).

All data is SYNTHETIC. The tests generate data in memory and never write files.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import data_generator as dg  # noqa: E402


@pytest.fixture(scope="module")
def generated() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate both tables once with the project seed."""
    rng = np.random.default_rng(dg.SEED)
    products = dg.generate_products(rng)
    sales = dg.generate_monthly_sales(products, rng)
    return products, sales


def test_products_columns_and_rows(generated):
    products, _ = generated
    expected = ["sku_id", "category", "unit_cost", "unit_price",
                "lead_time_days", "current_stock"]
    assert list(products.columns) == expected
    assert len(products) == dg.N_SKUS
    assert products["sku_id"].is_unique
    assert products.isna().sum().sum() == 0
    assert set(products["category"]) <= set(dg.CATEGORIES)


def test_products_value_ranges(generated):
    products, _ = generated
    assert products["unit_cost"].between(1.0, 500.0).all()
    assert products["lead_time_days"].between(3, 45).all()
    assert (products["current_stock"] >= 0).all()
    # List price is always above cost because every markup is above 1
    assert (products["unit_price"] > products["unit_cost"]).all()


def test_sales_columns_and_row_count(generated):
    products, sales = generated
    assert list(sales.columns) == ["sku_id", "month", "units_sold", "revenue"]
    assert len(sales) == dg.N_SKUS * dg.N_MONTHS
    assert set(sales["sku_id"]) == set(products["sku_id"])
    assert not sales.duplicated(["sku_id", "month"]).any()
    assert sales["month"].min() == "2024-01-01"
    assert sales["month"].max() == "2025-12-01"


def test_sales_values_non_negative_and_consistent(generated):
    _, sales = generated
    assert (sales["units_sold"] >= 0).all()
    assert (sales["revenue"] >= 0).all()
    # Revenue is zero exactly when no units were sold (price is always positive)
    assert ((sales["units_sold"] == 0) == (sales["revenue"] == 0)).all()


def test_generator_is_reproducible():
    def build():
        rng = np.random.default_rng(dg.SEED)
        products = dg.generate_products(rng)
        return products, dg.generate_monthly_sales(products, rng)

    p1, s1 = build()
    p2, s2 = build()
    pd.testing.assert_frame_equal(p1, p2)
    pd.testing.assert_frame_equal(s1, s2)

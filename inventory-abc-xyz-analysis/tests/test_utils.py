"""Tests for the reusable inventory logic in src/utils.py.

All data is SYNTHETIC. The tests use small hand-made inputs and in-memory generated data.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import data_generator as dg  # noqa: E402
import utils  # noqa: E402


def test_classify_abc_known_values_and_index_order():
    # Unsorted input: the result must keep the original index and order
    revenue = pd.Series([4.0, 70.0, 6.0, 20.0], index=["d", "a", "c", "b"])
    result = utils.classify_abc(revenue, 0.80, 0.95)
    # Cumulative share before each SKU: a=0, b=0.70, c=0.90, d=0.96
    assert result.to_dict() == {"a": "A", "b": "A", "c": "B", "d": "C"}
    assert list(result.index) == list(revenue.index)


def test_classify_abc_edge_cases():
    assert (utils.classify_abc(pd.Series([0.0, 0.0])) == "C").all()
    with pytest.raises(ValueError):
        utils.classify_abc(pd.Series([1.0, 2.0]), 0.9, 0.8)


def test_classify_xyz_thresholds_and_missing_cv():
    cv = pd.Series([0.2, 0.5, 0.8, 1.0, 1.5, np.nan])
    result = utils.classify_xyz(cv, 0.5, 1.0)
    assert list(result) == ["X", "X", "Y", "Y", "Z", "Z"]


def test_service_level_z():
    assert utils.service_level_z(0.95) == pytest.approx(1.645, abs=1e-3)
    assert utils.service_level_z(0.5) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        utils.service_level_z(1.0)


def test_safety_stock_and_reorder_point_formulas():
    z = 1.645
    base = utils.safety_stock(10.0, 30, z)
    assert float(base) == pytest.approx(z * 10.0)
    # A lead time four times longer doubles safety stock (square-root rule)
    assert float(utils.safety_stock(10.0, 120, z)) == pytest.approx(2 * float(base))
    # Zero variability means zero safety stock
    assert float(utils.safety_stock(0.0, 30, z)) == 0.0

    # 30 units/month over half a month plus 5 units of safety stock
    assert float(utils.reorder_point(30.0, 15, 5.0)) == pytest.approx(20.0)


def test_add_policy_columns_on_generated_data():
    rng = np.random.default_rng(dg.SEED)
    products = dg.generate_products(rng)
    sales = dg.generate_monthly_sales(products, rng)

    summary = utils.sku_demand_stats(products, sales)
    assert len(summary) == dg.N_SKUS

    df = utils.add_policy_columns(summary, service_level=0.95)
    assert set(df["abc"]) <= {"A", "B", "C"}
    assert set(df["xyz"]) <= {"X", "Y", "Z"}
    assert set(df["cell"]) <= set(utils.POLICIES)
    assert (df["safety_stock"] >= 0).all()
    assert (df["reorder_point"] >= df["safety_stock"]).all()
    # Flag and shortfall must agree with the reorder point rule
    assert (df["needs_replenishment"] == (df["current_stock"] <= df["reorder_point"])).all()
    assert (df.loc[~df["needs_replenishment"], "shortfall_units"] == 0).all()
    # Class A must hold the largest revenue share and must not be empty
    shares = df.groupby("abc")["total_revenue"].sum()
    assert shares["A"] > 0.75 * df["total_revenue"].sum()

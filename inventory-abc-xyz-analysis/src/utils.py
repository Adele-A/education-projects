"""Reusable logic for the ABC/XYZ analysis (kept free of printing and file I/O so it can be tested).

All data in this project is SYNTHETIC.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

DAYS_PER_MONTH = 30.0

# Suggested inventory policy for each ABC/XYZ cell
POLICIES = {
    "AX": "High value, stable: continuous review, tight safety stock, just-in-time replenishment",
    "AY": "High value, variable: frequent review, forecast-driven safety stock",
    "AZ": "High value, erratic: review manually, consider make-to-order or buffer for key items",
    "BX": "Medium value, stable: automatic reorder at the reorder point",
    "BY": "Medium value, variable: periodic review with a moderate safety stock",
    "BZ": "Medium value, erratic: keep a small buffer, review demand regularly",
    "CX": "Low value, stable: order in large batches, minimal attention",
    "CY": "Low value, variable: simple periodic ordering, relaxed control",
    "CZ": "Low value, erratic: candidate for range reduction or order-on-demand",
}

# Scalar or column-like input accepted by the inventory formulas
ArrayLike = float | np.ndarray | pd.Series


def sku_demand_stats(products: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Build one row per SKU: revenue, mean/std of monthly units, CV, plus master data."""
    agg = sales.groupby("sku_id").agg(
        total_units=("units_sold", "sum"),
        total_revenue=("revenue", "sum"),
        mean_monthly_units=("units_sold", "mean"),
        std_monthly_units=("units_sold", "std"),
    ).reset_index()
    # A SKU with a single month would give NaN std; treat it as no measurable variation
    agg["std_monthly_units"] = agg["std_monthly_units"].fillna(0.0)
    # CV is undefined when mean demand is zero
    agg["cv"] = agg["std_monthly_units"] / agg["mean_monthly_units"].replace(0, np.nan)
    return products.merge(agg, on="sku_id", how="left")


def classify_abc(revenue: pd.Series, a_threshold: float = 0.80,
                 b_threshold: float = 0.95) -> pd.Series:
    """ABC class from cumulative revenue share.

    SKUs are ranked by revenue. A SKU is class A if the cumulative share of all
    higher-ranked SKUs is below a_threshold (so the SKU crossing the threshold is
    still A), B if below b_threshold, otherwise C. Zero total revenue gives all C.
    """
    if not 0 < a_threshold < b_threshold <= 1:
        raise ValueError("Thresholds must satisfy 0 < a_threshold < b_threshold <= 1")
    total = revenue.sum()
    if total <= 0:
        return pd.Series("C", index=revenue.index)
    ordered = revenue.sort_values(ascending=False, kind="mergesort")
    share_before = (ordered.cumsum() - ordered) / total
    labels = np.where(share_before < a_threshold, "A",
                      np.where(share_before < b_threshold, "B", "C"))
    return pd.Series(labels, index=ordered.index).reindex(revenue.index)


def classify_xyz(cv: pd.Series, x_threshold: float = 0.5,
                 y_threshold: float = 1.0) -> pd.Series:
    """XYZ class from the coefficient of variation: X (stable), Y (variable), Z (erratic).

    Undefined CV (no demand at all) is treated as Z.
    """
    if not 0 < x_threshold < y_threshold:
        raise ValueError("Thresholds must satisfy 0 < x_threshold < y_threshold")
    labels = np.where(cv <= x_threshold, "X", np.where(cv <= y_threshold, "Y", "Z"))
    labels = np.where(cv.isna(), "Z", labels)
    return pd.Series(labels, index=cv.index)


def service_level_z(service_level: float) -> float:
    """Z-score of the normal distribution for a target cycle service level."""
    if not 0.5 <= service_level < 1:
        raise ValueError("service_level must be in [0.5, 1)")
    return float(norm.ppf(service_level))


def safety_stock(std_monthly_units: ArrayLike, lead_time_days: ArrayLike,
                 z: float) -> np.ndarray:
    """Safety stock = z * demand std over the lead time, in units.

    Monthly std is scaled to the lead time with the square-root rule
    (independent periods). Lead time itself is treated as fixed.
    Accepts scalars or column-like inputs and returns a numpy array.
    """
    lead_months = np.asarray(lead_time_days, dtype=float) / DAYS_PER_MONTH
    result = z * np.asarray(std_monthly_units, dtype=float) * np.sqrt(lead_months)
    return result


def reorder_point(mean_monthly_units: ArrayLike, lead_time_days: ArrayLike,
                  safety_stock_units: ArrayLike) -> np.ndarray:
    """Reorder point in units = expected demand during the lead time + safety stock.

    Accepts scalars or column-like inputs and returns a numpy array.
    """
    lead_months = np.asarray(lead_time_days, dtype=float) / DAYS_PER_MONTH
    return np.asarray(mean_monthly_units, dtype=float) * lead_months + safety_stock_units


def add_policy_columns(summary: pd.DataFrame, service_level: float = 0.95,
                       a_threshold: float = 0.80, b_threshold: float = 0.95,
                       x_threshold: float = 0.5, y_threshold: float = 1.0) -> pd.DataFrame:
    """Add ABC, XYZ, cell, safety stock, reorder point and replenishment flags."""
    out = summary.copy()
    z = service_level_z(service_level)
    out["abc"] = classify_abc(out["total_revenue"], a_threshold, b_threshold)
    out["xyz"] = classify_xyz(out["cv"], x_threshold, y_threshold)
    out["cell"] = out["abc"] + out["xyz"]
    out["safety_stock"] = np.ceil(
        safety_stock(out["std_monthly_units"], out["lead_time_days"], z))
    out["reorder_point"] = np.ceil(
        reorder_point(out["mean_monthly_units"], out["lead_time_days"], out["safety_stock"]))
    # Replenish when stock on hand has reached or fallen below the reorder point
    out["needs_replenishment"] = out["current_stock"] <= out["reorder_point"]
    out["shortfall_units"] = (out["reorder_point"] - out["current_stock"]).clip(lower=0)
    return out

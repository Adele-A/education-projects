"""Generate SYNTHETIC inventory data for the ABC/XYZ analysis project.

Creates two CSV tables in the data/ folder (relative to the project root):
  - products.csv       : one row per SKU (master data)
  - monthly_sales.csv  : monthly units and revenue per SKU

All data is artificial and produced with a fixed random seed.
Run from the project root:  python src/data_generator.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"

SEED = 42
N_SKUS = 200
N_MONTHS = 24
START_MONTH = "2024-01-01"

# Category -> (median unit cost, lognormal sigma of cost, markup range)
CATEGORIES = {
    "Electronics": (80.0, 0.7, (1.25, 1.60)),
    "Home": (25.0, 0.6, (1.40, 1.90)),
    "Office": (10.0, 0.5, (1.50, 2.20)),
    "Tools": (35.0, 0.6, (1.35, 1.80)),
    "Toys": (15.0, 0.5, (1.60, 2.40)),
}


def generate_products(rng: np.random.Generator) -> pd.DataFrame:
    """Create the SKU master table (cost, price, lead time, mean demand, stock)."""
    sku_ids = [f"SKU{i:04d}" for i in range(1, N_SKUS + 1)]
    cat_names = list(CATEGORIES.keys())
    category = rng.choice(cat_names, size=N_SKUS, p=[0.2, 0.25, 0.2, 0.2, 0.15])

    unit_cost = np.empty(N_SKUS)
    unit_price = np.empty(N_SKUS)
    for i, cat in enumerate(category):
        median, sigma, (lo, hi) = CATEGORIES[cat]
        cost = float(np.clip(rng.lognormal(np.log(median), sigma), 1.0, 500.0))
        unit_cost[i] = round(cost, 2)
        unit_price[i] = round(unit_cost[i] * rng.uniform(lo, hi), 2)

    lead_time_days = rng.integers(3, 46, size=N_SKUS)

    # Heavy-tailed base demand creates a few very large SKUs and a long tail (Pareto-like)
    base_demand = np.clip(rng.lognormal(4.0, 1.1, size=N_SKUS), 5, 5000)

    # Current stock expressed as a random share of monthly demand (0.3 to 3 months)
    current_stock = np.round(base_demand * rng.uniform(0.3, 3.0, size=N_SKUS)).astype(int)

    products = pd.DataFrame({
        "sku_id": sku_ids,
        "category": category,
        "unit_cost": unit_cost,
        "unit_price": unit_price,
        "lead_time_days": lead_time_days,
        "current_stock": current_stock,
    })
    # Keep the latent base demand aside for the sales generator (not saved)
    products.attrs["base_demand"] = base_demand
    return products


def generate_monthly_sales(products: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Create monthly sales per SKU with variable demand and seasonality."""
    base_demand = products.attrs["base_demand"]
    months = pd.date_range(START_MONTH, periods=N_MONTHS, freq="MS")
    month_idx = np.arange(N_MONTHS)

    # Variability group per SKU: stable, moderate, erratic (drives the XYZ classes)
    group = rng.choice(3, size=N_SKUS, p=[0.45, 0.35, 0.20])
    cv_low = np.array([0.10, 0.40, 0.80])[group]
    cv_high = np.array([0.40, 0.80, 1.50])[group]
    cv = rng.uniform(cv_low, cv_high)

    # Seasonality: about half of the SKUs have a yearly sine pattern
    seasonal = rng.random(N_SKUS) < 0.5
    amplitude = np.where(seasonal, rng.uniform(0.1, 0.4, size=N_SKUS), 0.0)
    phase = rng.uniform(0, 2 * np.pi, size=N_SKUS)

    # Intermittent demand: about 10% of SKUs have occasional zero-sales months
    intermittent = rng.random(N_SKUS) < 0.10

    rows = []
    for i in range(N_SKUS):
        season = 1 + amplitude[i] * np.sin(2 * np.pi * month_idx / 12 + phase[i])
        mean = base_demand[i] * season
        # Gamma noise with the chosen coefficient of variation
        shape = 1.0 / cv[i] ** 2
        units = rng.gamma(shape, mean * cv[i] ** 2)
        if intermittent[i]:
            units = units * (rng.random(N_MONTHS) > 0.2)
        units = np.round(units).astype(int)

        price = products.loc[i, "unit_price"]
        # Realised price slightly below list price because of discounts
        revenue = np.round(units * price * rng.uniform(0.90, 1.00, size=N_MONTHS), 2)

        rows.append(pd.DataFrame({
            "sku_id": products.loc[i, "sku_id"],
            "month": months.strftime("%Y-%m-%d"),
            "units_sold": units,
            "revenue": revenue,
        }))

    return pd.concat(rows, ignore_index=True)


def main() -> None:
    rng = np.random.default_rng(SEED)
    os.makedirs(DATA_DIR, exist_ok=True)

    products = generate_products(rng)
    sales = generate_monthly_sales(products, rng)

    products.to_csv(DATA_DIR / "products.csv", index=False)
    sales.to_csv(DATA_DIR / "monthly_sales.csv", index=False)

    print(f"Saved {len(products)} rows to {DATA_DIR / 'products.csv'}")
    print(f"Saved {len(sales)} rows to {DATA_DIR / 'monthly_sales.csv'}")


if __name__ == "__main__":
    main()

"""Generate a SYNTHETIC apartment sales dataset.

Creates two tables in data/:
    districts.csv  - fictional city districts
    apartments.csv - simulated apartment sales with prices

Usage (from the project root):
    python src/data_generator.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"

SEED = 42
N_APARTMENTS = 5000
REFERENCE_YEAR = 2025
MISSING_CEILING_SHARE = 0.05

# name, zone, distance to the city center (km), share of all sales
DISTRICTS = [
    ("Old Town", "central", 1.0, 0.05),
    ("Riverside", "central", 2.5, 0.07),
    ("Market Quarter", "central", 3.0, 0.07),
    ("University Hill", "middle", 5.0, 0.09),
    ("Garden District", "middle", 6.0, 0.09),
    ("Lakeview", "middle", 7.5, 0.10),
    ("Station Park", "middle", 8.0, 0.11),
    ("Westfield", "outer", 11.0, 0.11),
    ("North Meadows", "outer", 13.0, 0.12),
    ("Factory Row", "outer", 14.0, 0.08),
    ("Pine Heights", "outer", 16.0, 0.06),
    ("East Gate", "outer", 18.0, 0.05),
]

# Multipliers applied to the price per square meter
BUILDING_EFFECT = {"panel": 0.93, "brick": 1.02, "monolithic": 1.07}
CONDITION_EFFECT = {
    "needs_renovation": 0.87,
    "standard": 1.00,
    "renovated": 1.10,
    "designer": 1.22,
}


def generate_districts() -> pd.DataFrame:
    """Return the table of fictional districts."""
    return pd.DataFrame(
        {
            "district_id": np.arange(1, len(DISTRICTS) + 1),
            "district_name": [d[0] for d in DISTRICTS],
            "zone": [d[1] for d in DISTRICTS],
            "distance_to_center_km": [d[2] for d in DISTRICTS],
        }
    )


def generate_base_prices(rng: np.random.Generator) -> np.ndarray:
    """Return a hidden base price per square meter (USD) for each district.

    Prices fall with distance from the center, with a random district effect.
    The values are not saved: a model has to learn them from the sales.
    """
    distance = np.array([d[2] for d in DISTRICTS])
    trend = 1500 + 2200 * np.exp(-distance / 8)
    return trend * rng.lognormal(mean=0.0, sigma=0.08, size=len(DISTRICTS))


def generate_apartments(rng: np.random.Generator, n_rows: int = N_APARTMENTS) -> pd.DataFrame:
    """Return simulated apartment sales."""
    base_prices = generate_base_prices(rng)

    # Location
    shares = np.array([d[3] for d in DISTRICTS])
    district_idx = rng.choice(len(DISTRICTS), size=n_rows, p=shares / shares.sum())

    # Size: the number of rooms determines the typical area
    rooms = rng.choice([1, 2, 3, 4, 5], size=n_rows, p=[0.27, 0.36, 0.25, 0.09, 0.03])
    typical_area = np.array([38, 56, 78, 105, 135])[rooms - 1]
    area = np.clip(rng.normal(typical_area, 0.13 * typical_area), 18, 180).round(1)

    # Building: construction period, then type, then height
    period = rng.choice(3, size=n_rows, p=[0.40, 0.25, 0.35])
    year_built = rng.integers(
        np.array([1955, 1990, 2010])[period],
        np.array([1990, 2010, 2026])[period],
    )
    old = year_built < 1990
    type_draw = rng.random(n_rows)
    building_type = np.where(
        old,
        np.where(type_draw < 0.65, "panel", "brick"),
        np.select([type_draw < 0.15, type_draw < 0.45], ["panel", "brick"], "monolithic"),
    )
    total_floors = np.select(
        [building_type == "panel", building_type == "brick"],
        [rng.choice([5, 9, 12, 16], size=n_rows), rng.integers(3, 13, size=n_rows)],
        rng.integers(9, 31, size=n_rows),
    )
    floor = rng.integers(1, total_floors + 1)

    # Apartment attributes
    ceiling_mean = np.select(
        [building_type == "panel", building_type == "brick"], [2.55, 2.80], 2.90
    )
    ceiling_height = np.clip(rng.normal(ceiling_mean, 0.12), 2.4, 3.5).round(2)
    condition = rng.choice(list(CONDITION_EFFECT), size=n_rows, p=[0.18, 0.44, 0.29, 0.09])
    metro_distance = np.clip(rng.gamma(2.0, 400, size=n_rows), 50, 3000).round().astype(int)
    has_balcony = rng.binomial(1, 0.68, size=n_rows)
    has_parking = rng.binomial(1, np.where(year_built >= 2010, 0.55, 0.18))

    # Sale date over two years
    day_offset = rng.integers(0, 731, size=n_rows)
    sale_date = pd.Timestamp("2024-01-01") + pd.to_timedelta(day_offset, unit="D")

    # Price per square meter: base district price times attribute effects
    age = REFERENCE_YEAR - year_built
    price_per_sqm = (
        base_prices[district_idx]
        * (area / 60) ** -0.08  # larger apartments are cheaper per square meter
        * pd.Series(building_type).map(BUILDING_EFFECT).to_numpy()
        * pd.Series(condition).map(CONDITION_EFFECT).to_numpy()
        # Depreciation is non-linear: fast for new buildings, then levels off
        * (1 - 0.22 * (1 - np.exp(-age / 25)))
        * np.where(floor == 1, 0.94, 1.0)
        * np.where(floor == total_floors, 0.97, 1.0)
        * (1 - 0.05 * np.log(metro_distance / 500))
        * (1 + 0.12 * (ceiling_height - 2.7))
        * (1 + 0.02 * has_balcony)
        * (1 + 0.06 * has_parking)
        * (1 + 0.05 * day_offset / 365)  # gradual market growth
        * rng.lognormal(mean=0.0, sigma=0.09, size=n_rows)  # unexplained noise
    )
    price = np.clip(price_per_sqm * area, 20_000, 2_000_000)
    price = (np.round(price / 100) * 100).astype(int)

    # Some listings do not report the ceiling height (the price still uses it)
    missing = rng.random(n_rows) < MISSING_CEILING_SHARE
    ceiling_height = np.where(missing, np.nan, ceiling_height)

    return pd.DataFrame(
        {
            "apartment_id": np.arange(1, n_rows + 1),
            "district_id": district_idx + 1,
            "sale_date": sale_date.strftime("%Y-%m-%d"),
            "area_sqm": area,
            "rooms": rooms,
            "floor": floor,
            "total_floors": total_floors,
            "year_built": year_built,
            "building_type": building_type,
            "condition": condition,
            "ceiling_height_m": ceiling_height,
            "distance_to_metro_m": metro_distance,
            "has_balcony": has_balcony,
            "has_parking": has_parking,
            "price_usd": price,
        }
    )


def main() -> None:
    """Generate both tables and save them as CSV files."""
    rng = np.random.default_rng(SEED)
    districts = generate_districts()
    apartments = generate_apartments(rng)

    os.makedirs(DATA_DIR, exist_ok=True)
    for name, table in (("districts", districts), ("apartments", apartments)):
        path = DATA_DIR / f"{name}.csv"
        table.to_csv(path, index=False)
        print(f"Saved {len(table)} rows to {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()

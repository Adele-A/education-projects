"""Generate SYNTHETIC car insurance data for the claims analysis project.

Two tables are written to the data/ folder:
    policies.csv - one row per policy (observation year 2024)
    claims.csv   - one row per claim, linked to policies by policy_id

Run from the project root:
    python src/data_generator.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_DIR / "data"

SEED: int = 42
N_POLICIES: int = 5000

YEAR_START: np.datetime64 = np.datetime64("2024-01-01")
DAYS_IN_YEAR: int = 366  # 2024 is a leap year

REGIONS: list[str] = ["urban", "suburban", "rural"]
REGION_PROBS: list[float] = [0.45, 0.35, 0.20]

VEHICLE_TYPES: list[str] = ["hatchback", "sedan", "suv", "sports"]
VEHICLE_TYPE_PROBS: list[float] = [0.30, 0.35, 0.28, 0.07]
# Typical price of a new vehicle by type
NEW_VEHICLE_PRICE: dict[str, int] = {
    "hatchback": 18000,
    "sedan": 26000,
    "suv": 34000,
    "sports": 45000,
}

# Multipliers of the annual claim frequency
REGION_FREQ: dict[str, float] = {"urban": 1.25, "suburban": 1.00, "rural": 0.80}
VEHICLE_FREQ: dict[str, float] = {"hatchback": 0.95, "sedan": 1.00, "suv": 1.05, "sports": 1.35}
BASE_FREQUENCY: float = 0.12

CLAIM_TYPES: list[str] = ["collision", "third_party_liability", "glass", "theft", "weather"]
CLAIM_TYPE_PROBS: list[float] = [0.45, 0.22, 0.18, 0.05, 0.10]
# Gamma distribution parameters of the claim amount: (mean, shape)
SEVERITY_PARAMS: dict[str, tuple[float, float]] = {
    "collision": (3200, 1.8),
    "third_party_liability": (4800, 1.1),
    "glass": (420, 4.0),
    "theft": (9000, 2.0),
    "weather": (1800, 2.0),
}
MIN_CLAIM: int = 50
MAX_CLAIM: int = 100000


def generate_policies(rng: np.random.Generator, n: int = N_POLICIES) -> pd.DataFrame:
    """Create the policy table."""
    # Driver profile
    driver_age = np.clip(18 + rng.gamma(3.0, 8.5, n), 18, 85).astype(int)
    licence_delay = rng.poisson(2.0, n)  # years between age 18 and getting a licence
    years_licensed = np.clip(driver_age - 18 - licence_delay, 0, None)

    # Vehicle and usage
    region = rng.choice(REGIONS, size=n, p=REGION_PROBS)
    vehicle_type = rng.choice(VEHICLE_TYPES, size=n, p=VEHICLE_TYPE_PROBS)
    vehicle_age = np.clip(rng.gamma(2.0, 3.2, n), 0, 20).astype(int)

    new_price = np.array([NEW_VEHICLE_PRICE[v] for v in vehicle_type])
    depreciation = 0.90 ** vehicle_age
    vehicle_value = new_price * depreciation * rng.lognormal(0.0, 0.18, n)
    vehicle_value = np.clip(vehicle_value, 3000, 90000).round(0).astype(int)

    mileage_median = np.select(
        [region == "urban", region == "suburban"], [10000, 13000], default=16000
    )
    annual_mileage = mileage_median * rng.lognormal(0.0, 0.35, n)
    annual_mileage = np.clip(annual_mileage, 2000, 50000).round(-2).astype(int)

    # Claims in the three years before 2024 (more common for inexperienced drivers)
    prior_rate = np.where(years_licensed < 5, 0.40, 0.22)
    prior_claims = np.clip(rng.poisson(prior_rate), 0, 4)
    prior_claims[years_licensed == 0] = 0

    # Coverage period: most policies are renewals starting on 1 January,
    # the rest are new business; a small share is cancelled early.
    is_renewal = rng.random(n) < 0.60
    start_offset = np.where(is_renewal, 0, rng.integers(1, 336, n))
    days_left = DAYS_IN_YEAR - start_offset
    is_cancelled = rng.random(n) < 0.08
    covered_days = np.where(is_cancelled, rng.integers(30, days_left + 1), days_left)

    start_date = YEAR_START + start_offset.astype("timedelta64[D]")
    end_date = start_date + (covered_days - 1).astype("timedelta64[D]")
    exposure_years = (covered_days / DAYS_IN_YEAR).round(4)

    # Charged annual premium: a deliberately simple tariff with some noise
    age_loading = np.select([driver_age < 25, driver_age < 30], [1.60, 1.20], default=1.0)
    region_loading = np.where(region == "urban", 1.15, 1.0)
    annual_premium = (
        (250 + 0.012 * vehicle_value)
        * age_loading
        * region_loading
        * (1 + 0.12 * prior_claims)
        * rng.lognormal(0.0, 0.08, n)
    )
    annual_premium = np.clip(annual_premium, 200, 3000).round(2)

    return pd.DataFrame(
        {
            "policy_id": [f"P{i:05d}" for i in range(1, n + 1)],
            "driver_age": driver_age,
            "years_licensed": years_licensed,
            "region": region,
            "vehicle_type": vehicle_type,
            "vehicle_age": vehicle_age,
            "vehicle_value": vehicle_value,
            "annual_mileage": annual_mileage,
            "prior_claims": prior_claims,
            "start_date": start_date,
            "end_date": end_date,
            "exposure_years": exposure_years,
            "annual_premium": annual_premium,
        }
    )


def expected_frequency(policies: pd.DataFrame) -> np.ndarray:
    """Return the expected number of claims per full year for each policy."""
    age = policies["driver_age"].to_numpy()

    # Young drivers are riskier; risk rises slightly again for the oldest drivers
    age_effect = 1 + 1.1 * np.exp(-(age - 18) / 7) + 0.015 * np.clip(age - 65, 0, None)
    experience_effect = np.where(policies["years_licensed"] < 2, 1.20, 1.0)
    mileage_effect = (policies["annual_mileage"].to_numpy() / 12000) ** 0.4
    history_effect = np.exp(0.25 * policies["prior_claims"].to_numpy())

    return (
        BASE_FREQUENCY
        * age_effect
        * experience_effect
        * mileage_effect
        * history_effect
        * policies["region"].map(REGION_FREQ).to_numpy()
        * policies["vehicle_type"].map(VEHICLE_FREQ).to_numpy()
    )


def generate_claims(policies: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Create the claim table for the given policies."""
    n = len(policies)

    # Unobserved driver-level risk (mean 1) adds mild overdispersion
    frailty = rng.gamma(4.0, 0.25, n)
    rate = expected_frequency(policies) * policies["exposure_years"].to_numpy() * frailty
    claim_counts = rng.poisson(rate)

    # One row per claim, carrying over the policy attributes needed below
    claims = policies.loc[policies.index.repeat(claim_counts)].reset_index(drop=True)
    m = len(claims)

    covered_days = (claims["end_date"] - claims["start_date"]).dt.days.to_numpy() + 1
    day_offset = rng.integers(0, covered_days)
    claims["claim_date"] = claims["start_date"] + pd.to_timedelta(day_offset, unit="D")
    claims["claim_type"] = rng.choice(CLAIM_TYPES, size=m, p=CLAIM_TYPE_PROBS)

    mean = claims["claim_type"].map({k: v[0] for k, v in SEVERITY_PARAMS.items()}).to_numpy(float)
    shape = claims["claim_type"].map({k: v[1] for k, v in SEVERITY_PARAMS.items()}).to_numpy(float)

    # Own-damage claims scale with vehicle value and are capped by it
    own_damage = claims["claim_type"].isin(["collision", "theft", "weather"]).to_numpy()
    value = claims["vehicle_value"].to_numpy(float)
    mean = np.where(own_damage, mean * (value / 20000) ** 0.5, mean)
    # Liability claims of young drivers tend to be more expensive
    young_liability = (claims["claim_type"] == "third_party_liability") & (claims["driver_age"] < 25)
    mean = np.where(young_liability, mean * 1.25, mean)

    amount = rng.gamma(shape, mean / shape)
    amount = np.where(own_damage, np.minimum(amount, value), amount)
    claims["claim_amount"] = np.clip(amount, MIN_CLAIM, MAX_CLAIM).round(2)

    claims = claims.sort_values(["claim_date", "policy_id"]).reset_index(drop=True)
    claims["claim_id"] = [f"C{i:05d}" for i in range(1, m + 1)]

    return claims[["claim_id", "policy_id", "claim_date", "claim_type", "claim_amount"]]


def main() -> None:
    """Generate both tables and save them as CSV files."""
    rng = np.random.default_rng(SEED)
    policies = generate_policies(rng)
    claims = generate_claims(policies, rng)

    os.makedirs(DATA_DIR, exist_ok=True)
    policies.to_csv(DATA_DIR / "policies.csv", index=False, date_format="%Y-%m-%d")
    claims.to_csv(DATA_DIR / "claims.csv", index=False, date_format="%Y-%m-%d")

    print("Synthetic data generated")
    print(f"  policies.csv: {len(policies)} rows")
    print(f"  claims.csv:   {len(claims)} rows")
    print(f"  saved to:     {DATA_DIR}")


if __name__ == "__main__":
    main()

"""Reusable feature preparation and metric functions for the claims models.

The functions have no side effects (no file access, printing or plotting),
so they can be tested on small hand-made tables.
"""

import numpy as np
import pandas as pd

# Categorical rating factors: column -> (reference level, other levels).
# Coefficients are interpreted relative to the reference level. The levels are
# fixed here so that training and test data always get the same columns.
CATEGORICAL_LEVELS: dict[str, tuple[str, list[str]]] = {
    "age_band": ("40-49", ["18-24", "25-29", "30-39", "50-64", "65-85"]),
    "region": ("suburban", ["urban", "rural"]),
    "vehicle_type": ("sedan", ["hatchback", "suv", "sports"]),
}

# Reference values used to centre the continuous features
REFERENCE_MILEAGE = 12000
REFERENCE_VEHICLE_VALUE = 20000
NEW_DRIVER_YEARS = 2  # fewer licensed years than this counts as a new driver


def build_features(table: pd.DataFrame) -> pd.DataFrame:
    """Turn policy attributes into the numeric design matrix of the GLMs.

    The table needs the columns age_band, region, vehicle_type, years_licensed,
    annual_mileage, vehicle_value, vehicle_age and prior_claims. An unknown or
    missing category raises ValueError instead of silently being treated as the
    reference level.
    """
    features = pd.DataFrame({"const": 1.0}, index=table.index)

    for column, (reference, levels) in CATEGORICAL_LEVELS.items():
        values = table[column].astype(str)
        unknown = sorted(set(values) - {reference, *levels})
        if unknown:
            raise ValueError(f"Unknown values in column {column}: {unknown}")
        for level in levels:
            features[f"{column}: {level}"] = (values == level).astype(float)

    features["new_driver"] = (table["years_licensed"] < NEW_DRIVER_YEARS).astype(float)
    features["log_mileage"] = np.log(table["annual_mileage"] / REFERENCE_MILEAGE)
    features["log_vehicle_value"] = np.log(table["vehicle_value"] / REFERENCE_VEHICLE_VALUE)
    features["vehicle_age"] = table["vehicle_age"].astype(float)
    features["prior_claims"] = table["prior_claims"].astype(float)
    return features


def relativities(result) -> pd.DataFrame:
    """Multiplicative effects exp(coefficient) of a log-link GLM with 95% CI.

    The intercept is left out because it is a base level, not a relativity.
    """
    interval = result.conf_int()
    table = pd.DataFrame(
        {
            "relativity": np.exp(result.params),
            "ci_low": np.exp(interval[0]),
            "ci_high": np.exp(interval[1]),
            "p_value": result.pvalues,
        }
    )
    return table.drop(index="const")


def deviance_explained(model_deviance: float, baseline_deviance: float) -> float:
    """Share of the baseline deviance removed by the model (can be negative)."""
    if baseline_deviance <= 0:
        raise ValueError("Baseline deviance must be positive")
    return 1.0 - model_deviance / baseline_deviance


def lorenz_curve(
    actual_cost: np.ndarray, score: np.ndarray, exposure: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative shares of exposure and actual cost, ordered from low to high score."""
    order = np.argsort(np.asarray(score), kind="stable")
    cost = np.asarray(actual_cost, dtype=float)[order]
    weight = np.asarray(exposure, dtype=float)[order]
    if cost.sum() <= 0 or weight.sum() <= 0:
        raise ValueError("Total cost and total exposure must be positive")

    x = np.concatenate([[0.0], np.cumsum(weight) / weight.sum()])
    y = np.concatenate([[0.0], np.cumsum(cost) / cost.sum()])
    return x, y


def gini_coefficient(
    actual_cost: np.ndarray, score: np.ndarray, exposure: np.ndarray
) -> float:
    """Gini coefficient of the ordering given by score.

    Zero means the ordering does not separate cheap from expensive policies;
    higher values mean more of the cost sits with high-score policies.
    """
    x, y = lorenz_curve(actual_cost, score, exposure)
    area = np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)  # trapezoidal rule
    return float(1.0 - 2.0 * area)


def bootstrap_gini_difference(
    actual_cost: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    exposure: np.ndarray,
    n_samples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """95% bootstrap interval of Gini(score_a) - Gini(score_b)."""
    cost, a, b, weight = (
        np.asarray(v, dtype=float) for v in (actual_cost, score_a, score_b, exposure)
    )
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_samples):
        idx = rng.integers(0, len(cost), len(cost))  # resample policies
        if cost[idx].sum() == 0:
            continue
        differences.append(
            gini_coefficient(cost[idx], a[idx], weight[idx])
            - gini_coefficient(cost[idx], b[idx], weight[idx])
        )
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)


def quantile_summary(table: pd.DataFrame, score: str, n_groups: int = 5) -> pd.DataFrame:
    """Summarise policies in equally sized groups ordered by the score column.

    The table needs claim_cost, expected_cost, earned_premium and exposure_years.
    Group 1 has the lowest scores.
    """
    # Ranking first gives unique values, so tied scores cannot break qcut
    group = pd.qcut(
        table[score].rank(method="first"), n_groups, labels=range(1, n_groups + 1)
    )
    summary = table.groupby(group, observed=True).agg(
        policies=("claim_cost", "size"),
        exposure_years=("exposure_years", "sum"),
        claim_cost=("claim_cost", "sum"),
        expected_cost=("expected_cost", "sum"),
        earned_premium=("earned_premium", "sum"),
    )
    summary.index.name = "group"
    summary["actual_per_year"] = summary["claim_cost"] / summary["exposure_years"]
    summary["expected_per_year"] = summary["expected_cost"] / summary["exposure_years"]
    summary["loss_ratio"] = summary["claim_cost"] / summary["earned_premium"]
    return summary

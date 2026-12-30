"""Claim frequency and severity models for the SYNTHETIC car insurance data.

Fits a Poisson GLM (frequency) and a Gamma GLM with log link (severity) on a
training set, evaluates both on held-out policies, combines them into a pure
premium and compares it with the charged premium.

Run from the project root (after python src/data_generator.py):
    python src/analysis.py
"""

import json

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: charts are only saved to files

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance
from sklearn.model_selection import train_test_split

from eda import FIGURES_DIR, PROJECT_DIR, build_policy_view, load_data, print_header, save_figure
from utils import (
    bootstrap_gini_difference,
    build_features,
    deviance_explained,
    gini_coefficient,
    quantile_summary,
    relativities,
)

REPORTS_DIR = PROJECT_DIR / "reports"
RANDOM_STATE = 42
TEST_SIZE = 0.25


def fit_frequency(train: pd.DataFrame):
    """Poisson GLM of claim counts with log(exposure) as offset.

    scale="X2" gives quasi-Poisson standard errors: the coefficients are those of
    the Poisson model, but the intervals reflect the estimated dispersion.
    """
    model = sm.GLM(
        train["claim_count"],
        build_features(train),
        family=sm.families.Poisson(),
        offset=np.log(train["exposure_years"]),
    )
    return model.fit(scale="X2")


def fit_severity(train_claims: pd.DataFrame):
    """Gamma GLM with log link for the amount of a single claim.

    Claim type is not a feature because it is unknown when a policy is priced.
    """
    model = sm.GLM(
        train_claims["claim_amount"],
        build_features(train_claims),
        family=sm.families.Gamma(link=sm.families.links.Log()),
    )
    return model.fit()


def predict_annual_frequency(result, table: pd.DataFrame) -> np.ndarray:
    """Expected number of claims for a full year of exposure."""
    features = build_features(table)
    return np.asarray(result.predict(features, offset=np.zeros(len(features))))


def evaluate_frequency(result, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Compare the frequency model with a constant-frequency baseline on test data."""
    exposure = test["exposure_years"].to_numpy()
    predicted = predict_annual_frequency(result, test) * exposure
    base_rate = train["claim_count"].sum() / train["exposure_years"].sum()

    model_dev = mean_poisson_deviance(test["claim_count"], predicted)
    base_dev = mean_poisson_deviance(test["claim_count"], base_rate * exposure)
    return {
        "test_poisson_deviance": model_dev,
        "test_baseline_poisson_deviance": base_dev,
        "test_deviance_explained": deviance_explained(model_dev, base_dev),
        "test_actual_claims": int(test["claim_count"].sum()),
        "test_predicted_claims": predicted.sum(),
        # Pearson chi-square / residual degrees of freedom; 1 under a Poisson model
        "train_dispersion": result.pearson_chi2 / result.df_resid,
    }


def evaluate_severity(result, train_claims: pd.DataFrame, test_claims: pd.DataFrame) -> dict:
    """Compare the severity model with a constant-severity baseline on test claims."""
    actual = test_claims["claim_amount"]
    predicted = np.asarray(result.predict(build_features(test_claims)))
    baseline = np.full(len(actual), train_claims["claim_amount"].mean())

    model_dev = mean_gamma_deviance(actual, predicted)
    base_dev = mean_gamma_deviance(actual, baseline)
    return {
        "test_gamma_deviance": model_dev,
        "test_baseline_gamma_deviance": base_dev,
        "test_deviance_explained": deviance_explained(model_dev, base_dev),
        "test_actual_mean_severity": actual.mean(),
        "test_predicted_mean_severity": predicted.mean(),
    }


def add_pure_premium(test: pd.DataFrame, frequency_model, severity_model) -> pd.DataFrame:
    """Add annual pure premium, expected cost and price adequacy to test policies."""
    scored = test.copy()
    severity = np.asarray(severity_model.predict(build_features(scored)))
    scored["pure_premium"] = predict_annual_frequency(frequency_model, scored) * severity
    # Expected cost over the time the policy was actually covered
    scored["expected_cost"] = scored["pure_premium"] * scored["exposure_years"]
    # Above 1: the expected claim cost is higher than the charged premium
    scored["cost_to_premium"] = scored["pure_premium"] / scored["annual_premium"]
    return scored


def evaluate_pure_premium(scored: pd.DataFrame) -> dict:
    """Overall calibration and risk ordering of the model versus the charged premium."""
    cost = scored["claim_cost"]
    exposure = scored["exposure_years"]
    low, high = bootstrap_gini_difference(
        cost, scored["pure_premium"], scored["annual_premium"], exposure, seed=RANDOM_STATE
    )
    return {
        "test_actual_cost": cost.sum(),
        "test_expected_cost": scored["expected_cost"].sum(),
        "test_actual_to_expected": cost.sum() / scored["expected_cost"].sum(),
        "test_earned_premium": scored["earned_premium"].sum(),
        "test_loss_ratio": cost.sum() / scored["earned_premium"].sum(),
        "test_gini_model": gini_coefficient(cost, scored["pure_premium"], exposure),
        "test_gini_charged_premium": gini_coefficient(cost, scored["annual_premium"], exposure),
        "test_gini_difference_ci_low": low,
        "test_gini_difference_ci_high": high,
    }


def print_metrics(title: str, metrics: dict) -> None:
    """Print a labelled block of metrics."""
    print_header(title)
    for name, value in metrics.items():
        text = f"{value:,}" if isinstance(value, int) else f"{value:,.4f}"
        print(f"  {name:<36}{text}")


def plot_relativities(frequency: pd.DataFrame, severity: pd.DataFrame) -> None:
    """Forest plot of the frequency and severity relativities."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
    positions = np.arange(len(frequency))

    for ax, table, title in zip(axes, [frequency, severity], ["Frequency", "Severity"]):
        errors = [
            table["relativity"] - table["ci_low"],
            table["ci_high"] - table["relativity"],
        ]
        ax.errorbar(table["relativity"], positions, xerr=errors, fmt="o", capsize=3)
        ax.axvline(1.0, color="black", linestyle="--")
        ax.set_xscale("log")
        ax.set_title(f"{title} relativities (95% CI)")
        ax.set_xlabel("Multiplicative effect (log scale)")

    axes[0].set_yticks(positions, frequency.index)
    axes[0].invert_yaxis()  # the y axis is shared, so this flips both panels
    save_figure(fig, "model_relativities.png")


def plot_pricing(by_risk: pd.DataFrame, by_adequacy: pd.DataFrame) -> None:
    """Calibration by predicted risk and loss ratio by cost-to-premium group."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(by_risk.index.astype(int), by_risk["actual_per_year"], "o-", label="Actual")
    axes[0].plot(by_risk.index.astype(int), by_risk["expected_per_year"], "s--", label="Model")
    axes[0].set_title("Test set: claim cost by predicted risk group")
    axes[0].set_xlabel("Pure premium group (1 = lowest)")
    axes[0].set_ylabel("Claim cost per policy year")
    axes[0].set_xticks(by_risk.index.astype(int))
    axes[0].legend()

    axes[1].bar(by_adequacy.index.astype(int), by_adequacy["loss_ratio"], color="steelblue")
    overall = by_adequacy["claim_cost"].sum() / by_adequacy["earned_premium"].sum()
    axes[1].axhline(overall, color="black", linestyle="--", label="Test set average")
    axes[1].set_title("Test set: loss ratio by cost-to-premium group")
    axes[1].set_xlabel("Model cost / charged premium group (1 = lowest)")
    axes[1].set_ylabel("Actual loss ratio")
    axes[1].set_xticks(by_adequacy.index.astype(int))
    axes[1].legend()
    save_figure(fig, "pricing_evaluation.png")


def to_builtin(value):
    """Convert NumPy scalars so that json can serialise them."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialise {type(value)}")


def main() -> None:
    """Fit, evaluate and report the frequency and severity models."""
    policies, claims = load_data()
    view = build_policy_view(policies, claims)
    print("Claim frequency and severity models (synthetic data)")

    # Split by policy, so all claims of one policy stay on the same side
    train, test = train_test_split(view, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_claims = claims.merge(train, on="policy_id", how="inner")
    test_claims = claims.merge(test, on="policy_id", how="inner")
    split = {
        "train_policies": len(train),
        "test_policies": len(test),
        "train_claims": len(train_claims),
        "test_claims": len(test_claims),
    }
    print_metrics("Train/test split", split)

    frequency_model = fit_frequency(train)
    severity_model = fit_severity(train_claims)
    print(f"\nFrequency model converged: {frequency_model.converged}")
    print(f"Severity model converged:  {severity_model.converged}")

    frequency_effects = relativities(frequency_model)
    severity_effects = relativities(severity_model)
    print_header("Frequency relativities (quasi-Poisson GLM, training data)")
    print(frequency_effects.round(4).to_string())
    print_header("Severity relativities (Gamma GLM, training data)")
    print(severity_effects.round(4).to_string())

    frequency_metrics = evaluate_frequency(frequency_model, train, test)
    severity_metrics = evaluate_severity(severity_model, train_claims, test_claims)
    scored = add_pure_premium(test, frequency_model, severity_model)
    pricing_metrics = evaluate_pure_premium(scored)

    print_metrics("Frequency model, held-out evaluation", frequency_metrics)
    print_metrics("Severity model, held-out evaluation", severity_metrics)
    print_metrics("Pure premium, held-out evaluation", pricing_metrics)

    by_risk = quantile_summary(scored, "pure_premium")
    by_adequacy = quantile_summary(scored, "cost_to_premium")
    print_header("Test policies by predicted pure premium group")
    print(by_risk.round(3).to_string())
    print_header("Test policies by model cost / charged premium group")
    print(by_adequacy.round(3).to_string())

    FIGURES_DIR.mkdir(exist_ok=True)
    print_header("Charts")
    plot_relativities(frequency_effects, severity_effects)
    plot_pricing(by_risk, by_adequacy)

    report = {
        "data": "synthetic",
        "random_state": RANDOM_STATE,
        "split": split,
        "frequency": frequency_metrics,
        "severity": severity_metrics,
        "pure_premium": pricing_metrics,
        "frequency_relativities": frequency_effects.to_dict(orient="index"),
        "severity_relativities": severity_effects.to_dict(orient="index"),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / "metrics.json"
    path.write_text(json.dumps(report, indent=2, default=to_builtin), encoding="utf-8")
    print(f"  saved {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()

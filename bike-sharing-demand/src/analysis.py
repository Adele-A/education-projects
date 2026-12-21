"""Regression analysis of hourly demand on the SYNTHETIC bike rentals data.

Compares three models on a time-based hold-out set (the most recent 20% of
days):
  1. Profile baseline: mean rentals per (working_day, hour).
  2. Ridge regression with hour dummies and weather/calendar features.
  3. Gradient boosting (HistGradientBoostingRegressor, random_state=42).

Prints labelled metrics, saves charts to figures/ and a summary to
reports/metrics.json.

Run from the project root:
    python src/analysis.py
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import (TARGET, build_features, fit_profile_baseline, load_data,
                   predict_profile_baseline, regression_metrics,
                   time_based_split)

PROJECT_DIR = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_DIR / "figures"
REPORTS_DIR = PROJECT_DIR / "reports"

RANDOM_STATE = 42
TEST_FRACTION = 0.2


def print_metrics(name: str, metrics: dict) -> None:
    """Print one model's metrics on a single labelled line.

    Args:
        name: Model name.
        metrics: Dict with ``mae``, ``rmse`` and ``r2``.
    """
    print(f"{name:<28} MAE = {metrics['mae']:8.2f} | "
          f"RMSE = {metrics['rmse']:8.2f} | R2 = {metrics['r2']:7.3f}")


def plot_predictions(test: pd.DataFrame, pred: np.ndarray) -> None:
    """Save a time-series and a scatter view of the best model's predictions.

    Args:
        test: Test table (with ``datetime`` and target).
        pred: Predictions of the gradient boosting model for ``test``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: first 7 days of the test period, hour by hour
    n = min(7 * 24, len(test))
    axes[0].plot(test["datetime"].iloc[:n], test[TARGET].iloc[:n],
                 label="Actual", linewidth=1.5)
    axes[0].plot(test["datetime"].iloc[:n], pred[:n],
                 label="Predicted (gradient boosting)", linewidth=1.5)
    axes[0].set_title("Hourly rentals: first 7 test days (synthetic data)")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Total rentals per hour")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend()

    # Right: predicted vs actual for the whole test set
    axes[1].scatter(test[TARGET], pred, s=10, alpha=0.4)
    top = max(test[TARGET].max(), pred.max())
    axes[1].plot([0, top], [0, top], color="red", linestyle="--",
                 label="Perfect prediction")
    axes[1].set_title("Predicted vs actual (test set)")
    axes[1].set_xlabel("Actual total rentals")
    axes[1].set_ylabel("Predicted total rentals")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_predictions.png", dpi=120)
    plt.close(fig)


def plot_importance(importance: pd.Series) -> None:
    """Save a horizontal bar chart of permutation importances.

    Args:
        importance: Mean increase in MAE after shuffling, indexed by feature.
    """
    ordered = importance.sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(ordered.index, ordered.values)
    ax.set_title("Permutation importance on test set (gradient boosting)")
    ax.set_xlabel("Increase in MAE when the feature is shuffled")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)


def main() -> None:
    """Train, evaluate and report the demand models."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = load_data()
    origin = df["datetime"].min()
    train, test = time_based_split(df, TEST_FRACTION)
    y_train, y_test = train[TARGET], test[TARGET]

    print("=== SPLIT (time-based hold-out) ===")
    print(f"Train: {len(train)} rows, {train['datetime'].min()} to {train['datetime'].max()}")
    print(f"Test:  {len(test)} rows, {test['datetime'].min()} to {test['datetime'].max()}")

    results = {}

    # 1. Profile baseline
    profile = fit_profile_baseline(train)
    pred_base = predict_profile_baseline(profile, test)
    results["profile_baseline"] = regression_metrics(y_test, pred_base)

    # 2. Ridge regression (hour dummies, scaled features)
    x_train_lin = build_features(train, hour_dummies=True, origin=origin)
    x_test_lin = build_features(test, hour_dummies=True, origin=origin)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(x_train_lin, y_train)
    pred_ridge = np.clip(ridge.predict(x_test_lin), 0, None)
    results["ridge_regression"] = regression_metrics(y_test, pred_ridge)

    # 3. Gradient boosting (numeric hour, handles interactions on its own)
    x_train_gb = build_features(train, origin=origin)
    x_test_gb = build_features(test, origin=origin)
    gbr = HistGradientBoostingRegressor(random_state=RANDOM_STATE)
    gbr.fit(x_train_gb, y_train)
    pred_gbr = np.clip(gbr.predict(x_test_gb), 0, None)
    results["gradient_boosting"] = regression_metrics(y_test, pred_gbr)

    print("\n=== TEST SET METRICS ===")
    print_metrics("Profile baseline", results["profile_baseline"])
    print_metrics("Ridge regression", results["ridge_regression"])
    print_metrics("Gradient boosting", results["gradient_boosting"])

    # Which features matter most for the best model? Shuffle each on the test set.
    perm = permutation_importance(
        gbr, x_test_gb, y_test, n_repeats=5, random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error")
    importance = pd.Series(perm.importances_mean, index=x_test_gb.columns)
    importance = importance.sort_values(ascending=False)
    print("\n=== PERMUTATION IMPORTANCE (increase in test MAE), gradient boosting ===")
    print(importance.round(3).to_string())

    # Error by weather category for the best model
    err = pd.DataFrame({"weather": test["weather"].to_numpy(),
                        "abs_error": np.abs(y_test.to_numpy() - pred_gbr),
                        "actual": y_test.to_numpy()})
    by_weather = err.groupby("weather").agg(
        hours=("abs_error", "size"), mean_actual=("actual", "mean"),
        mae=("abs_error", "mean"))
    print("\n=== GRADIENT BOOSTING ERROR BY WEATHER (test set) ===")
    print(by_weather.round(2).to_string())

    plot_predictions(test, pred_gbr)
    plot_importance(importance)

    summary = {
        "note": "All data is synthetic, generated by src/data_generator.py.",
        "target": TARGET,
        "split": {
            "type": "time-based hold-out by whole days",
            "test_fraction": TEST_FRACTION,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "train_start": str(train["datetime"].min()),
            "train_end": str(train["datetime"].max()),
            "test_start": str(test["datetime"].min()),
            "test_end": str(test["datetime"].max()),
        },
        "random_state": RANDOM_STATE,
        "test_metrics": results,
        "permutation_importance_mae": {k: float(v) for k, v in importance.items()},
    }
    out_path = REPORTS_DIR / "metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved metrics to {out_path}")
    print(f"Saved charts to {FIGURES_DIR}")


if __name__ == "__main__":
    main()

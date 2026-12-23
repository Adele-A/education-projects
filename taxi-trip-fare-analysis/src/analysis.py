"""Train and evaluate pre-trip fare models on the SYNTHETIC taxi data.

Compares a median baseline, a distance-only regression, a linear regression and
a random forest. Saves charts to figures/ and metrics to reports/metrics.json.
Run src/data_generator.py first, then from the project root: python src/analysis.py
"""
import json

# eda selects the non-interactive Agg backend before pyplot is imported
from eda import PROJECT_DIR, FIGURES_DIR, load_data, save_figure

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from utils import (CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES,
                   TARGET, build_features, regression_metrics, time_split)

REPORTS_DIR = PROJECT_DIR / "reports"
RANDOM_STATE = 42
TEST_FRACTION = 0.2
CV_SPLITS = 5


def make_pipeline(model, numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES):
    """Combine feature selection, one-hot encoding and a regression model."""
    transformers = [("numeric", "passthrough", list(numeric))]
    if categorical:
        encoder = OneHotEncoder(handle_unknown="ignore")
        transformers.append(("categorical", encoder, list(categorical)))
    # Columns not listed above are dropped
    return Pipeline([("prepare", ColumnTransformer(transformers)),
                     ("model", model)])


def make_models():
    """Return the models to compare, from simplest to most flexible."""
    forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                   random_state=RANDOM_STATE)
    return {
        "median_baseline": make_pipeline(DummyRegressor(strategy="median")),
        "distance_only": make_pipeline(
            LinearRegression(),
            numeric=["straight_distance_km", "same_zone"], categorical=[]),
        "linear_regression": make_pipeline(LinearRegression()),
        "random_forest": make_pipeline(forest),
    }


def cross_validate_mae(model, x, y):
    """Mean MAE over expanding-window folds (rows must be in time order)."""
    scores = []
    for fit_index, valid_index in TimeSeriesSplit(n_splits=CV_SPLITS).split(x):
        model.fit(x.iloc[fit_index], y.iloc[fit_index])
        predicted = model.predict(x.iloc[valid_index])
        scores.append(regression_metrics(y.iloc[valid_index], predicted)["mae"])
    return float(np.mean(scores))


def evaluate_models(train, test, zones):
    """Cross-validate on train, then fit on all of train and score on test."""
    x_train = build_features(train, zones)
    x_test = build_features(test, zones)
    y_train, y_test = train[TARGET], test[TARGET]

    results, predictions = {}, {}
    for name, model in make_models().items():
        cv_mae = cross_validate_mae(model, x_train, y_train)
        model.fit(x_train, y_train)
        predictions[name] = model.predict(x_test)
        results[name] = {"cv_mae": cv_mae,
                         **regression_metrics(y_test, predictions[name])}
    return results, predictions


def errors_by_route(test, zones, predicted):
    """Test metrics separately for airport and city routes."""
    is_airport = build_features(test, zones)["airport_route"].to_numpy() == 1
    summary = {}
    for label, mask in (("airport", is_airport), ("city", ~is_airport)):
        if mask.any():
            metrics = regression_metrics(test[TARGET].to_numpy()[mask],
                                         predicted[mask])
            summary[label] = {"trips": int(mask.sum()), **metrics}
    return summary


def describe_period(table):
    """Row count and date range of a data split."""
    return {
        "trips": int(len(table)),
        "first_pickup": str(table["pickup_datetime"].min()),
        "last_pickup": str(table["pickup_datetime"].max()),
    }


def plot_model_comparison(results):
    """Bar chart of test MAE for every model."""
    names = list(results)
    values = [results[name]["mae"] for name in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(names, values)
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.invert_yaxis()
    ax.margins(x=0.12)  # room for the value labels
    ax.set_xlabel("Test MAE (currency units, lower is better)")
    ax.set_title("Fare prediction error by model (synthetic data)")
    save_figure(fig, "model_comparison.png")


def plot_predictions(actual, predicted, model_name):
    """Predicted against actual fare, and residuals against predicted fare."""
    actual = np.asarray(actual)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))

    left.scatter(actual, predicted, s=10, alpha=0.4)
    limits = [min(actual.min(), predicted.min()),
              max(actual.max(), predicted.max())]
    left.plot(limits, limits, color="black", linestyle="--",
              label="Perfect prediction")
    left.set_xlabel("Actual fare")
    left.set_ylabel("Predicted fare")
    left.legend()

    right.scatter(predicted, actual - predicted, s=10, alpha=0.4)
    right.axhline(0, color="black", linestyle="--")
    right.set_xlabel("Predicted fare")
    right.set_ylabel("Residual (actual - predicted)")

    fig.suptitle(f"Test set: {model_name} (synthetic data)")
    save_figure(fig, "predicted_vs_actual.png")


def main():
    """Split by time, compare the models and save charts and metrics."""
    trips, zones = load_data()
    train, test = time_split(trips, TEST_FRACTION)
    print("Note: all data is synthetic.")
    for label, table in (("Train", train), ("Test", test)):
        period = describe_period(table)
        print(f"{label}: {period['trips']} trips, "
              f"{period['first_pickup']} to {period['last_pickup']}")

    results, predictions = evaluate_models(train, test, zones)
    # The model is chosen on training folds only, never on the test set
    selected = min(results, key=lambda name: results[name]["cv_mae"])
    by_route = errors_by_route(test, zones, predictions[selected])

    print("\n=== Model results (cv_mae: training folds; other columns: test) ===")
    print(pd.DataFrame(results).T.round(3).to_string())
    print(f"\nSelected model (lowest cross-validation MAE): {selected}")

    baseline_mae = results["median_baseline"]["mae"]
    reduction = (1 - results[selected]["mae"] / baseline_mae) * 100
    print(f"Test MAE reduction vs median baseline: {reduction:.1f}%")

    print(f"\n=== Test metrics by route type: {selected} ===")
    print(pd.DataFrame(by_route).T.round(3).to_string())

    FIGURES_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    print()
    plot_model_comparison(results)
    plot_predictions(test[TARGET], predictions[selected], selected)

    report = {
        "data": "synthetic",
        "target": TARGET,
        "features": FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
        "cv_splits": CV_SPLITS,
        "train": describe_period(train),
        "test": describe_period(test),
        "models": results,
        "selected_model": selected,
        "test_mae_reduction_vs_baseline_pct": float(reduction),
        "selected_model_by_route": by_route,
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / "metrics.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()

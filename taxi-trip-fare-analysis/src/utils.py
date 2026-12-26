"""Reusable feature preparation and metric functions for the fare model.

The data used by this project is SYNTHETIC. Feature preparation reads only
values that are known before a trip starts.
"""
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

TARGET = "fare_amount"

# Trip columns that are available at booking time (rain is taken from a forecast)
PRE_TRIP_COLUMNS = ["pickup_datetime", "pickup_zone_id", "dropoff_zone_id",
                    "passenger_count", "is_rainy"]

CATEGORICAL_FEATURES = ["pickup_zone_id", "dropoff_zone_id", "hour", "weekday"]
NUMERIC_FEATURES = ["straight_distance_km", "same_zone", "airport_route",
                    "downtown_route", "is_weekend", "is_night", "is_rush_hour",
                    "is_rainy", "passenger_count"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_features(trips: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    """Return the model feature table, one row per trip, in the input order.

    Only PRE_TRIP_COLUMNS are read from trips, so post-trip values such as the
    driven distance or duration cannot leak into the features.
    """
    data = trips[PRE_TRIP_COLUMNS]
    lookup = zones.set_index("zone_id")

    used_ids = pd.concat([data["pickup_zone_id"], data["dropoff_zone_id"]])
    unknown = sorted(set(used_ids) - set(lookup.index))
    if unknown:
        raise ValueError(f"Unknown zone ids: {unknown}")

    pickup = lookup.loc[data["pickup_zone_id"]]
    dropoff = lookup.loc[data["dropoff_zone_id"]]
    pickup_type = pickup["zone_type"].to_numpy()
    dropoff_type = dropoff["zone_type"].to_numpy()

    features = data[["pickup_zone_id", "dropoff_zone_id",
                     "passenger_count", "is_rainy"]].copy()
    times = data["pickup_datetime"].dt
    features["hour"] = times.hour
    features["weekday"] = times.dayofweek  # 0 = Monday

    # Straight line between zone centers: a rough stand-in for road distance
    features["straight_distance_km"] = np.hypot(
        dropoff["x_km"].to_numpy() - pickup["x_km"].to_numpy(),
        dropoff["y_km"].to_numpy() - pickup["y_km"].to_numpy(),
    )
    features["same_zone"] = (
        data["pickup_zone_id"] == data["dropoff_zone_id"]).astype(int)
    features["airport_route"] = (
        (pickup_type == "airport") | (dropoff_type == "airport")).astype(int)
    features["downtown_route"] = (
        (pickup_type == "downtown") | (dropoff_type == "downtown")).astype(int)

    weekend = features["weekday"] >= 5
    hour = features["hour"]
    features["is_weekend"] = weekend.astype(int)
    # Time windows treated as a published tariff schedule
    features["is_night"] = ((hour >= 20) | (hour < 6)).astype(int)
    features["is_rush_hour"] = (~weekend & hour.between(16, 19)).astype(int)

    return features[FEATURE_COLUMNS]


def time_split(
        df: pd.DataFrame,
        test_fraction: float = 0.2,
        time_column: str = "pickup_datetime",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into (train, test), where the test rows are the latest trips."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    ordered = df.sort_values(time_column, kind="stable")
    n_test = int(round(len(ordered) * test_fraction))
    if n_test == 0 or n_test == len(ordered):
        raise ValueError("Not enough rows for both a train and a test set")
    return ordered.iloc[:-n_test], ordered.iloc[-n_test:]


def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Return MAE, RMSE, R2 and the share of predictions within 20% of actual.

    y_true must be positive (fares are), because of the relative error.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and equally long")

    errors = y_pred - y_true
    total = np.sum((y_true - y_true.mean()) ** 2)
    # R2 is undefined when all actual values are identical
    r2 = float(1 - np.sum(errors ** 2) / total) if total > 0 else float("nan")
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "r2": r2,
        "within_20_pct": float(np.mean(np.abs(errors) <= 0.2 * y_true) * 100),
    }

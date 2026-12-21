"""Reusable helpers for the bike rentals analysis (SYNTHETIC data).

Contains data loading, a time-based train/test split, feature preparation,
a simple profile baseline and regression metric functions. These are kept
separate from src/analysis.py so that they can be unit tested.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "bike_rentals.csv"

TARGET = "total_rentals"
WEATHER_CATEGORIES = ["clear", "cloudy", "light_rain", "heavy_rain"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the rentals CSV, parse timestamps and sort chronologically.

    Args:
        path: Location of the CSV file.

    Returns:
        DataFrame sorted by ``datetime`` with a clean 0..n-1 index.

    Raises:
        FileNotFoundError: If the CSV does not exist yet.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/data_generator.py` first."
        )
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


def time_based_split(df: pd.DataFrame, test_fraction: float = 0.2):
    """Split a table into an earlier training part and a later test part.

    The split happens on whole days, so no day is shared between the sets.
    This mimics real forecasting: the model never sees the future.

    Args:
        df: Table with a ``datetime`` column.
        test_fraction: Share of days (the most recent ones) used for testing.

    Returns:
        Tuple ``(train, test)`` of DataFrames that keep the original index.

    Raises:
        ValueError: If ``test_fraction`` is not strictly between 0 and 1.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    days = df["datetime"].dt.normalize()
    unique_days = np.sort(days.unique())
    n_test_days = max(1, int(round(len(unique_days) * test_fraction)))
    n_test_days = min(n_test_days, len(unique_days) - 1)
    cutoff = unique_days[-n_test_days]
    is_test = days >= cutoff
    return df[~is_test], df[is_test]


def build_features(df: pd.DataFrame, hour_dummies: bool = False,
                   origin: pd.Timestamp = None) -> pd.DataFrame:
    """Create the model feature matrix from the raw rentals table.

    Args:
        df: Raw rentals table (columns as in ``data_description.md``).
        hour_dummies: If True, replace numeric ``hour`` by one-hot columns
            (hours 1-23, hour 0 is the reference). Useful for linear models.
        origin: Timestamp used as day zero of the ``day_index`` trend feature.
            Defaults to the first timestamp in ``df``.

    Returns:
        DataFrame of numeric features with the same index as ``df``.
    """
    if origin is None:
        origin = df["datetime"].min()
    origin = pd.Timestamp(origin).normalize()

    feats = pd.DataFrame(index=df.index)
    feats["month"] = df["month"]
    feats["is_weekend"] = df["is_weekend"]
    feats["is_holiday"] = df["is_holiday"]
    feats["working_day"] = df["working_day"]
    feats["temperature_c"] = df["temperature_c"]
    feats["feels_like_c"] = df["feels_like_c"]
    # Squared term lets a linear model capture the bell-shaped temperature effect
    feats["feels_like_sq"] = df["feels_like_c"] ** 2
    feats["humidity_pct"] = df["humidity_pct"]
    feats["wind_speed_kmh"] = df["wind_speed_kmh"]
    feats["day_index"] = (df["datetime"].dt.normalize() - origin).dt.days

    # Fixed category list keeps columns identical across train and test
    for cat in WEATHER_CATEGORIES[1:]:  # "clear" is the reference level
        feats[f"weather_{cat}"] = (df["weather"] == cat).astype(int)

    if hour_dummies:
        for h in range(1, 24):
            feats[f"hour_{h}"] = (df["hour"] == h).astype(int)
    else:
        feats["hour"] = df["hour"]
    return feats


def fit_profile_baseline(train: pd.DataFrame) -> pd.Series:
    """Fit a naive baseline: mean rentals per (working_day, hour) cell.

    Args:
        train: Training table with ``working_day``, ``hour`` and target.

    Returns:
        Series of mean target values indexed by (working_day, hour).
    """
    return train.groupby(["working_day", "hour"])[TARGET].mean()


def predict_profile_baseline(profile: pd.Series, df: pd.DataFrame) -> np.ndarray:
    """Predict with the profile baseline.

    Args:
        profile: Output of ``fit_profile_baseline``.
        df: Table with ``working_day`` and ``hour`` columns.

    Returns:
        Array of predictions; unseen cells fall back to the profile mean.
    """
    keys = pd.MultiIndex.from_frame(df[["working_day", "hour"]])
    pred = profile.reindex(keys).to_numpy(dtype=float)
    return np.where(np.isnan(pred), profile.mean(), pred)


def regression_metrics(y_true, y_pred) -> dict:
    """Compute MAE, RMSE and R^2 for a set of predictions.

    Args:
        y_true: Observed values.
        y_pred: Predicted values.

    Returns:
        Dict with keys ``mae``, ``rmse`` and ``r2`` (plain floats).

    Raises:
        ValueError: If the inputs differ in length or are empty.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and equal in shape")
    err = y_true - y_pred
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": r2,
    }

"""Reusable helpers for the dropout analysis (SYNTHETIC data).

Contains feature preparation, model pipeline construction and metric
functions. They are kept separate from src/analysis.py so they can be
unit tested.

Leakage rule: dropout is predicted from information available after the
first week of a course. Columns that describe the whole course (progress,
total sessions, watch time, quiz scores, ...) are never used as features.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Features known one week after enrollment
CATEGORICAL_FEATURES = ["country", "device", "acquisition_channel",
                        "prior_experience", "category", "difficulty"]
NUMERIC_FEATURES = ["age", "duration_weeks", "n_lessons", "is_free",
                    "price_usd", "first_week_sessions", "days_signup_to_enroll"]

# Columns that describe the full course and must never be used as features
LEAKAGE_COLUMNS = ["n_sessions", "lessons_completed", "progress_pct",
                   "watch_minutes", "quiz_avg_score", "forum_posts",
                   "completed", "dropout_week"]

TARGET = "dropout"


def load_tables(data_dir: Path) -> dict:
    """Read the three CSV tables with parsed dates."""
    data_dir = Path(data_dir)
    return {
        "learners": pd.read_csv(data_dir / "learners.csv", parse_dates=["signup_date"]),
        "courses": pd.read_csv(data_dir / "courses.csv"),
        "enrollments": pd.read_csv(data_dir / "enrollments.csv",
                                   parse_dates=["enroll_date"]),
    }


def build_dataset(learners: pd.DataFrame, courses: pd.DataFrame,
                  enrollments: pd.DataFrame) -> pd.DataFrame:
    """Join enrollments with learner and course attributes.

    Adds `days_signup_to_enroll` (known at enrollment time) and the
    target `dropout` (1 if the learner did not complete the course).
    """
    df = (enrollments
          .merge(learners, on="learner_id", how="left")
          .merge(courses, on="course_id", how="left"))
    df["days_signup_to_enroll"] = (df["enroll_date"] - df["signup_date"]).dt.days
    df[TARGET] = 1 - df["completed"]
    return df


def prepare_features(df: pd.DataFrame):
    """Return (X, y) with only the early-warning features and the dropout target."""
    features = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    overlap = set(features) & set(LEAKAGE_COLUMNS)
    if overlap:  # safety net against accidental leakage
        raise ValueError(f"Leakage columns used as features: {sorted(overlap)}")
    return df[features].copy(), df[TARGET].astype(int).copy()


def build_model(estimator, categorical: list, numeric: list) -> Pipeline:
    """Pipeline: one-hot encode categoricals, scale numerics, then the estimator."""
    transformers = []
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore",
                                                  sparse_output=False), categorical))
    if numeric:
        transformers.append(("num", StandardScaler(), numeric))
    return Pipeline([("prep", ColumnTransformer(transformers)),
                     ("model", estimator)])


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Classification metrics from predicted dropout probabilities."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, proba)),
        "threshold": float(threshold),
    }


def precision_at_top_fraction(y_true, proba, fraction: float = 0.2) -> dict:
    """Precision and lift among the highest-risk `fraction` of learners.

    Useful when the team can only contact a limited share of learners.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    k = max(1, int(math.ceil(len(y_true) * fraction)))
    top = np.argsort(-proba, kind="stable")[:k]
    precision = float(y_true[top].mean())
    base_rate = float(y_true.mean())
    lift = precision / base_rate if base_rate > 0 else float("nan")
    return {"fraction": float(fraction), "n_flagged": int(k),
            "precision": precision, "base_rate": base_rate, "lift": float(lift)}


def chi_square_test(df: pd.DataFrame, col: str, target: str = "completed") -> dict:
    """Chi-square test of independence between a segment column and the outcome.

    Also returns Cramer's V as an effect size (0 = no association, 1 = perfect).
    """
    table = pd.crosstab(df[col], df[target])
    chi2, p_value, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    min_dim = min(table.shape) - 1
    cramers_v = math.sqrt(chi2 / (n * min_dim)) if min_dim > 0 and n > 0 else float("nan")
    return {"column": col, "chi2": float(chi2), "dof": int(dof),
            "p_value": float(p_value), "cramers_v": float(cramers_v)}

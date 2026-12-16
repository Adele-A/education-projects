"""Tests for the helper functions in src/utils.py (SYNTHETIC data).

A dataset is generated in memory with the project's generator, so the CSV
files in the data folder and the figures are not needed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

import data_generator as dg  # noqa: E402
import utils  # noqa: E402


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    """Joined analysis table built from freshly generated synthetic tables."""
    rng = np.random.default_rng(dg.SEED)
    courses = dg.generate_courses(rng)
    learners, motivation = dg.generate_learners(rng)
    enrollments = dg.generate_enrollments(rng, learners, courses, motivation)
    # Dates are saved as text in the CSV files, so parse them as load_tables does
    learners = learners.assign(signup_date=pd.to_datetime(learners["signup_date"]))
    enrollments = enrollments.assign(
        enroll_date=pd.to_datetime(enrollments["enroll_date"]))
    return utils.build_dataset(learners, courses, enrollments)


def test_build_dataset_adds_target_and_delay(dataset):
    assert len(dataset) == dg.N_ENROLLMENTS
    assert (dataset[utils.TARGET] == 1 - dataset["completed"]).all()
    assert dataset["days_signup_to_enroll"].between(0, dg.MAX_ENROLL_DELAY_DAYS).all()


def test_prepare_features_has_no_leakage(dataset):
    X, y = utils.prepare_features(dataset)
    assert list(X.columns) == utils.CATEGORICAL_FEATURES + utils.NUMERIC_FEATURES
    assert not set(X.columns) & set(utils.LEAKAGE_COLUMNS)
    assert len(X) == len(y) == len(dataset)
    assert set(y.unique()) <= {0, 1}


def test_prepare_features_raises_on_leakage(dataset, monkeypatch):
    monkeypatch.setattr(utils, "NUMERIC_FEATURES",
                        utils.NUMERIC_FEATURES + ["progress_pct"])
    with pytest.raises(ValueError):
        utils.prepare_features(dataset)


def test_build_model_fits_and_predicts(dataset):
    X, y = utils.prepare_features(dataset)
    X, y = X.iloc[:600], y.iloc[:600]
    model = utils.build_model(LogisticRegression(max_iter=1000),
                              utils.CATEGORICAL_FEATURES, utils.NUMERIC_FEATURES)
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (600,)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_compute_metrics_perfect_and_threshold():
    y_true = [0, 0, 1, 1]
    proba = [0.1, 0.2, 0.8, 0.9]
    m = utils.compute_metrics(y_true, proba)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["brier"] == pytest.approx(0.025)
    # A very high threshold predicts no dropouts, so recall drops to 0
    assert utils.compute_metrics(y_true, proba, threshold=0.95)["recall"] == 0.0


def test_precision_at_top_fraction():
    y_true = [1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    proba = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    res = utils.precision_at_top_fraction(y_true, proba, 0.2)
    assert res["n_flagged"] == 2
    assert res["precision"] == pytest.approx(0.5)
    assert res["base_rate"] == pytest.approx(0.2)
    assert res["lift"] == pytest.approx(2.5)
    with pytest.raises(ValueError):
        utils.precision_at_top_fraction(y_true, proba, 0)


def test_chi_square_test_detects_association():
    # Perfect association between segment and outcome
    strong = pd.DataFrame({"seg": ["a"] * 100 + ["b"] * 100,
                           "completed": [1] * 100 + [0] * 100})
    res = utils.chi_square_test(strong, "seg")
    assert res["p_value"] < 0.001
    assert res["cramers_v"] > 0.9
    # No association: identical completion rate in every segment
    none = pd.DataFrame({"seg": ["a"] * 100 + ["b"] * 100,
                         "completed": ([1] * 50 + [0] * 50) * 2})
    res = utils.chi_square_test(none, "seg")
    assert res["p_value"] > 0.5
    assert res["cramers_v"] == pytest.approx(0.0, abs=1e-9)

"""Tests for the data preparation, modelling and metric functions in src/utils.py.

All inputs are tiny hand-made SYNTHETIC examples.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import pytest

from utils import (build_baseline, build_model, evaluate_predictions,
                   prepare_modeling_data, split_data, top_terms)


def test_prepare_drops_neutral_and_keeps_earliest_duplicate():
    reviews = pd.DataFrame({
        "review_id": [3, 1, 2, 4],  # deliberately not in order
        "sentiment": ["positive", "positive", "neutral", "negative"],
        "review_text": ["Great   KETTLE.", "great kettle.", "It is okay.",
                        "Bad lamp."],
    })

    prepared, counts = prepare_modeling_data(reviews)

    assert prepared["review_id"].tolist() == [1, 4]
    assert counts == {
        "all_reviews": 4,
        "neutral_removed": 1,
        "duplicates_removed": 1,
        "modeling_reviews": 2,
    }


def test_split_is_stratified_disjoint_and_reproducible():
    data = pd.DataFrame({
        "review_text": [f"review number {i}" for i in range(100)],
        "sentiment": ["negative"] * 30 + ["positive"] * 70,
        "rating": [1] * 30 + [5] * 70,
    })

    X_train, X_test, y_train, y_test = split_data(data)

    assert (len(X_train), len(X_test)) == (80, 20)
    assert y_test.value_counts().to_dict() == {"positive": 14, "negative": 6}
    assert set(X_train).isdisjoint(X_test)
    # The only input is the text, so the rating cannot leak into the features.
    assert X_train.name == "review_text"
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)
    pd.testing.assert_series_equal(X_test, split_data(data)[1])


def test_evaluate_predictions_matches_hand_calculation():
    y_true = ["negative", "negative", "positive", "positive", "positive"]
    y_pred = ["negative", "positive", "positive", "positive", "negative"]

    metrics = evaluate_predictions(y_true, y_pred)

    assert metrics["confusion_matrix"] == [[1, 1], [1, 2]]
    assert metrics["accuracy"] == pytest.approx(3 / 5)
    assert metrics["per_class"]["negative"] == {
        "precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert metrics["per_class"]["positive"]["f1"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx((1 / 2 + 2 / 3) / 2)


def test_model_learns_sentiment_words_and_reports_top_terms():
    nouns = ["kettle", "lamp", "fan"]
    texts = ([f"terrible {noun}" for noun in nouns] * 2
             + [f"excellent {noun}" for noun in nouns] * 2)
    labels = ["negative"] * 6 + ["positive"] * 6

    model = build_model().fit(texts, labels)
    terms = top_terms(model, n_terms=1).set_index("sentiment")

    assert model.predict(["terrible toaster", "excellent toaster"]).tolist() == [
        "negative", "positive"]
    assert terms.loc["negative", "term"] == "terrible"
    assert terms.loc["negative", "coefficient"] < 0
    assert terms.loc["positive", "term"] == "excellent"
    assert terms.loc["positive", "coefficient"] > 0


def test_baseline_always_predicts_majority_class():
    baseline = build_baseline().fit(
        ["good", "fine", "bad"], ["positive", "positive", "negative"])

    assert baseline.predict(["bad", "awful"]).tolist() == ["positive", "positive"]

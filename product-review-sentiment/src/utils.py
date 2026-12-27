"""Reusable data preparation, modelling and metric functions.

All data handled here is SYNTHETIC (see src/data_generator.py).
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
TEST_SIZE = 0.2
LABELS = ["negative", "positive"]  # neutral reviews are not modelled


def normalise_text(texts: pd.Series) -> pd.Series:
    """Lower-case texts and collapse whitespace, to compare them for duplicates."""
    return texts.str.lower().str.split().str.join(" ")


def prepare_modeling_data(reviews: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop neutral reviews and repeated texts.

    The earliest review (lowest review_id) of each repeated text is kept, so the
    same text cannot end up in both the training and the test set.

    Returns the prepared table and a dictionary of row counts.
    """
    non_neutral = reviews[reviews["sentiment"].isin(LABELS)].sort_values("review_id")
    is_duplicate = normalise_text(non_neutral["review_text"]).duplicated()
    prepared = non_neutral[~is_duplicate].reset_index(drop=True)
    counts = {
        "all_reviews": int(len(reviews)),
        "neutral_removed": int(len(reviews) - len(non_neutral)),
        "duplicates_removed": int(is_duplicate.sum()),
        "modeling_reviews": int(len(prepared)),
    }
    return prepared, counts


def split_data(
    data: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Stratified split into X_train, X_test, y_train, y_test.

    Only the review text is used as input. The rating defines the label and
    must never be a feature.
    """
    return tuple(train_test_split(
        data["review_text"],
        data["sentiment"],
        test_size=test_size,
        random_state=random_state,
        stratify=data["sentiment"],
    ))


def build_model() -> Pipeline:
    """TF-IDF features followed by logistic regression.

    Stop words are kept because words such as "not" carry sentiment, and word
    pairs let the model see short phrases such as "not good".
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("classifier", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
    ])


def build_baseline() -> DummyClassifier:
    """Baseline that always predicts the most frequent training class."""
    return DummyClassifier(strategy="most_frequent")


def evaluate_predictions(
    y_true: pd.Series | np.ndarray | list[str],
    y_pred: pd.Series | np.ndarray | list[str],
) -> dict:
    """Return accuracy, macro F1, per-class scores and the confusion matrix.

    y_true and y_pred may be lists, arrays or Series of labels.
    Confusion matrix rows are true labels and columns are predicted labels,
    both in the order given by LABELS.
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0)
    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(LABELS)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS,
                                   average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def top_terms(model: Pipeline, n_terms: int = 15) -> pd.DataFrame:
    """List the terms with the strongest coefficients for each class.

    For a binary logistic regression, negative coefficients push towards
    classes_[0] and positive coefficients towards classes_[1].
    """
    terms = model.named_steps["tfidf"].get_feature_names_out()
    classifier = model.named_steps["classifier"]
    coefficients = classifier.coef_[0]
    order = np.argsort(coefficients)

    rows = []
    for label, indices in ((classifier.classes_[0], order[:n_terms]),
                           (classifier.classes_[1], order[::-1][:n_terms])):
        for i in indices:
            rows.append({"sentiment": str(label), "term": str(terms[i]),
                         "coefficient": float(coefficients[i])})
    return pd.DataFrame(rows)

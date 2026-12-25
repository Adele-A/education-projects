"""Train and evaluate the sentiment classifier on SYNTHETIC review data.

Run from the project root, after the data has been generated:
    python src/analysis.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: charts are only saved to files

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from utils import (LABELS, RANDOM_STATE, TEST_SIZE, build_baseline, build_model,
                   evaluate_predictions, prepare_modeling_data, split_data,
                   top_terms)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "reviews.csv"
FIGURES_DIR = PROJECT_DIR / "figures"
REPORTS_DIR = PROJECT_DIR / "reports"

CV_FOLDS = 5
ERROR_EXAMPLES = 3  # misclassified reviews shown per error type


def load_reviews() -> pd.DataFrame:
    """Load the review table from data/."""
    if not DATA_PATH.exists():
        raise SystemExit("Data file not found. Run: python src/data_generator.py")
    return pd.read_csv(DATA_PATH)


def print_section(title: str) -> None:
    """Print a visible section header."""
    print(f"\n=== {title} ===")


def print_metrics(name: str, metrics: dict) -> None:
    """Print the test metrics of one model."""
    print_section(f"Test metrics: {name}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Macro F1: {metrics['macro_f1']:.3f}")
    print("\nPer class:")
    print(pd.DataFrame(metrics["per_class"]).T.astype({"support": int})
          .round(3).to_string())
    print("\nConfusion matrix (rows: true, columns: predicted):")
    matrix = pd.DataFrame(metrics["confusion_matrix"], index=LABELS, columns=LABELS)
    print(matrix.to_string())


def error_examples(texts: pd.Series, y_true: pd.Series, y_pred: np.ndarray,
                   negative_probability: np.ndarray) -> None:
    """Print the most confident mistakes of each type.

    texts, y_true and y_pred are aligned row by row; negative_probability holds
    the model's predicted P(negative) for the same rows.
    """
    results = pd.DataFrame({
        "text": texts,
        "true": y_true,
        "predicted": y_pred,
        "p_negative": negative_probability,
    })
    print_section("Error analysis")
    print(f"Misclassified test reviews: {(results['true'] != results['predicted']).sum()} "
          f"of {len(results)}")

    for true_label, predicted_label in (("negative", "positive"),
                                        ("positive", "negative")):
        errors = results[(results["true"] == true_label)
                         & (results["predicted"] == predicted_label)]
        # A confident miss has a low P(negative); a false alarm has a high one.
        errors = errors.sort_values("p_negative",
                                    ascending=(true_label == "negative"))
        print(f"\nTrue {true_label}, predicted {predicted_label}: {len(errors)}")
        for row in errors.head(ERROR_EXAMPLES).itertuples():
            print(f"  P(negative)={row.p_negative:.2f} | {row.text}")


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save a figure to figures/ and close it."""
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=120)
    plt.close(fig)
    print(f"Saved figures/{filename}")


def plot_confusion_matrix(metrics: dict) -> None:
    """Heatmap of the model's confusion matrix on the test set."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(metrics["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                xticklabels=LABELS, yticklabels=LABELS, cbar=False, ax=ax)
    ax.set_title("Test set confusion matrix (synthetic data)")
    ax.set_xlabel("Predicted sentiment")
    ax.set_ylabel("True sentiment")
    save_figure(fig, "confusion_matrix.png")


def plot_top_terms(terms: pd.DataFrame) -> None:
    """Horizontal bar charts of the most influential terms per class."""
    colors = {"negative": "#c0392b", "positive": "#27ae60"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    for ax, label in zip(axes, LABELS):
        subset = terms[terms["sentiment"] == label]
        ax.barh(subset["term"], subset["coefficient"].abs(), color=colors[label])
        ax.invert_yaxis()  # strongest term on top
        ax.set_title(f"Pushes towards {label}")
        ax.set_xlabel("Absolute coefficient")
    fig.suptitle("Most influential terms (synthetic data)")
    save_figure(fig, "top_terms.png")


def save_metrics(summary: dict) -> None:
    """Write the metrics summary to reports/metrics.json."""
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / "metrics.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved reports/metrics.json")


def main() -> None:
    """Prepare the data, train both models, evaluate and save the results."""
    print("Sentiment classification on SYNTHETIC review data")

    data, counts = prepare_modeling_data(load_reviews())
    X_train, X_test, y_train, y_test = split_data(data)

    print_section("Data preparation")
    for name, value in counts.items():
        print(f"{name}: {value}")
    print(f"training_reviews: {len(X_train)}")
    print(f"test_reviews: {len(X_test)}")
    print(f"negative share in test set: {y_test.eq('negative').mean():.3f}")

    # Cross-validation on the training set shows how stable the score is.
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                            random_state=RANDOM_STATE)
    cv_scores = cross_val_score(build_model(), X_train, y_train,
                                cv=folds, scoring="f1_macro")
    print_section(f"{CV_FOLDS}-fold cross-validation on the training set")
    print(f"Macro F1: mean {cv_scores.mean():.3f}, std {cv_scores.std():.3f}")

    baseline = build_baseline().fit(X_train, y_train)
    baseline_metrics = evaluate_predictions(y_test, baseline.predict(X_test))
    print_metrics("majority-class baseline", baseline_metrics)

    model = build_model().fit(X_train, y_train)
    predictions = model.predict(X_test)
    negative_index = list(model.classes_).index("negative")
    negative_probability = model.predict_proba(X_test)[:, negative_index]
    model_metrics = evaluate_predictions(y_test, predictions)
    model_metrics["roc_auc"] = float(
        roc_auc_score(y_test.eq("negative"), negative_probability))
    print_metrics("TF-IDF + logistic regression", model_metrics)
    print(f"\nROC AUC (negative class): {model_metrics['roc_auc']:.3f}")

    terms = top_terms(model)
    print_section("Most influential terms")
    print(terms.round(3).to_string(index=False))

    error_examples(X_test, y_test, predictions, negative_probability)

    print_section("Outputs")
    FIGURES_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="white")
    plot_confusion_matrix(model_metrics)
    plot_top_terms(terms)
    save_metrics({
        "data_note": "All data is synthetic.",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "labels": LABELS,
        "row_counts": {**counts,
                       "training_reviews": int(len(X_train)),
                       "test_reviews": int(len(X_test))},
        "cross_validation": {
            "folds": CV_FOLDS,
            "macro_f1_mean": float(cv_scores.mean()),
            "macro_f1_std": float(cv_scores.std()),
        },
        "baseline": baseline_metrics,
        "model": model_metrics,
    })


if __name__ == "__main__":
    main()

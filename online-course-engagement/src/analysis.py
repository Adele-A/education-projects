"""Dropout analysis and prediction on the SYNTHETIC Online Course Engagement data.

Steps:
    1. Statistical tests for segment differences in completion.
    2. Dropout models using only information available after week 1:
       a first-week-sessions baseline, logistic regression and gradient boosting.
    3. Evaluation: stratified 80/20 hold-out split (random_state=42) and
       5-fold cross-validation on the training part.
    4. Permutation importance of the best model (chosen by CV ROC AUC).

Outputs: console report, figures/roc_curves.png,
figures/permutation_importance.png and reports/metrics.json.

Run from the project root (after python src/data_generator.py):
    python src/analysis.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402
from sklearn.model_selection import (StratifiedKFold, cross_val_score,  # noqa: E402
                                     train_test_split)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import utils  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
FIGURES_DIR = PROJECT_DIR / "figures"
REPORTS_DIR = PROJECT_DIR / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5
SEGMENT_COLUMNS = ["device", "acquisition_channel", "prior_experience",
                   "country", "category", "difficulty", "pricing"]

pd.set_option("display.width", 120)


def section(title: str) -> None:
    """Print a section header."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def segment_tests(df: pd.DataFrame) -> dict:
    """Chi-square tests per segment plus a Mann-Whitney test on first-week sessions."""
    section("1. STATISTICAL TESTS FOR SEGMENT DIFFERENCES")
    df = df.assign(pricing=df["is_free"].map({1: "Free", 0: "Paid"}))
    rows = [utils.chi_square_test(df, col) for col in SEGMENT_COLUMNS]
    table = pd.DataFrame(rows).set_index("column")
    print("Chi-square test of independence (segment vs. completed):")
    print(table.round(4).to_string())

    drop = df.loc[df["dropout"] == 1, "first_week_sessions"]
    comp = df.loc[df["dropout"] == 0, "first_week_sessions"]
    u_stat, p_value = stats.mannwhitneyu(drop, comp, alternative="two-sided")
    print("\nMann-Whitney U test, first-week sessions (dropouts vs. completers):")
    print(f"  median dropouts: {drop.median():.1f}, median completers: {comp.median():.1f}")
    print(f"  U = {u_stat:.1f}, p-value = {p_value:.4g}")
    return {
        "chi_square": {r["column"]: {k: v for k, v in r.items() if k != "column"}
                       for r in rows},
        "mann_whitney_first_week_sessions": {
            "median_dropouts": float(drop.median()),
            "median_completers": float(comp.median()),
            "u_statistic": float(u_stat), "p_value": float(p_value)},
    }


def get_models() -> dict:
    """Candidate models as (pipeline, feature columns) pairs."""
    cat, num = utils.CATEGORICAL_FEATURES, utils.NUMERIC_FEATURES
    return {
        "Baseline: logistic, first-week sessions only": (
            utils.build_model(LogisticRegression(max_iter=1000),
                              [], ["first_week_sessions"]),
            ["first_week_sessions"]),
        "Logistic regression": (
            utils.build_model(LogisticRegression(max_iter=1000), cat, num),
            cat + num),
        "Gradient boosting": (
            utils.build_model(
                GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                           max_depth=3, random_state=RANDOM_STATE),
                cat, num),
            cat + num),
    }


def plot_roc(curves: dict) -> None:
    """ROC curves of all models on the hold-out set."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Random guess")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on hold-out set (synthetic data)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)


def plot_importance(imp: pd.DataFrame, model_name: str) -> None:
    """Bar chart of permutation importance (drop in ROC AUC)."""
    imp = imp.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(imp.index, imp["importance_mean"], xerr=imp["importance_std"],
            color="#4C72B0")
    ax.set_xlabel("Drop in ROC AUC when the feature is shuffled")
    ax.set_title(f"Permutation importance: {model_name}\n(hold-out set, synthetic data)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    if not all((DATA_DIR / f).exists()
               for f in ["learners.csv", "courses.csv", "enrollments.csv"]):
        print("Missing data files. Run 'python src/data_generator.py' first.")
        sys.exit(1)
    FIGURES_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    tables = utils.load_tables(DATA_DIR)
    df = utils.build_dataset(tables["learners"], tables["courses"],
                             tables["enrollments"])
    X, y = utils.prepare_features(df)

    section("0. DATASET")
    print(f"Enrollments: {len(df)}; dropout rate: {y.mean():.3f}")
    print(f"Features ({X.shape[1]}): {', '.join(X.columns)}")
    print("Excluded (full-course columns, would leak the outcome): "
          + ", ".join(utils.LEAKAGE_COLUMNS))

    test_results = segment_tests(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    section("2. MODEL EVALUATION")
    print(f"Train rows: {len(X_train)}, test rows: {len(X_test)} "
          f"(stratified, random_state={RANDOM_STATE})")
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    results, curves, fitted = {}, {}, {}
    for name, (pipe, cols) in get_models().items():
        cv_auc = cross_val_score(pipe, X_train[cols], y_train, cv=cv,
                                 scoring="roc_auc")
        pipe.fit(X_train[cols], y_train)
        proba = pipe.predict_proba(X_test[cols])[:, 1]
        metrics = utils.compute_metrics(y_test, proba)
        top20 = utils.precision_at_top_fraction(y_test, proba, 0.2)
        fpr, tpr, _ = roc_curve(y_test, proba)
        curves[name] = (fpr, tpr, metrics["roc_auc"])
        fitted[name] = (pipe, cols)
        results[name] = {
            "cv_roc_auc_mean": float(cv_auc.mean()),
            "cv_roc_auc_std": float(cv_auc.std()),
            "test_metrics": metrics,
            "top_20_percent_risk": top20,
        }
        print(f"\n--- {name} ---")
        print(f"CV ROC AUC ({N_FOLDS}-fold, train): {cv_auc.mean():.3f} +/- {cv_auc.std():.3f}")
        print("Hold-out metrics (threshold 0.5):")
        for k, v in metrics.items():
            print(f"  {k}: {v:.3f}")
        print(f"Top 20% highest-risk learners: precision {top20['precision']:.3f} "
              f"(base rate {top20['base_rate']:.3f}, lift {top20['lift']:.2f})")

    # Choose the best model by cross-validation, not by the hold-out set
    best_name = max(results, key=lambda n: results[n]["cv_roc_auc_mean"])
    section("3. BEST MODEL AND FEATURE IMPORTANCE")
    print(f"Best model by CV ROC AUC: {best_name}")

    pipe, cols = fitted[best_name]
    perm = permutation_importance(pipe, X_test[cols], y_test, scoring="roc_auc",
                                  n_repeats=10, random_state=RANDOM_STATE)
    imp = pd.DataFrame({"importance_mean": perm.importances_mean,
                        "importance_std": perm.importances_std}, index=cols)
    imp = imp.sort_values("importance_mean", ascending=False)
    print("Permutation importance on the hold-out set (drop in ROC AUC):")
    print(imp.round(4).to_string())

    section("4. SAVING OUTPUTS")
    plot_roc(curves)
    plot_importance(imp, best_name)
    summary = {
        "data_note": "Synthetic data generated by src/data_generator.py (seed 42).",
        "n_enrollments": int(len(df)),
        "dropout_rate": float(y.mean()),
        "features": list(X.columns),
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE,
                  "n_train": int(len(X_train)), "n_test": int(len(X_test))},
        "cv_folds": N_FOLDS,
        "models": results,
        "best_model_by_cv": best_name,
        "permutation_importance": {k: {"mean": float(r.importance_mean),
                                       "std": float(r.importance_std)}
                                   for k, r in imp.iterrows()},
        "segment_tests": test_results,
    }
    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    for path in [FIGURES_DIR / "roc_curves.png",
                 FIGURES_DIR / "permutation_importance.png",
                 REPORTS_DIR / "metrics.json"]:
        print("Saved", path.relative_to(PROJECT_DIR))


if __name__ == "__main__":
    main()

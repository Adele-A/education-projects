"""Exploratory data analysis for the SYNTHETIC Online Course Engagement data.

Loads the three CSV tables from data/, prints data quality checks, descriptive
statistics and a few aggregations, and saves charts to figures/.

Run the generator first, then this script, from the project root:
    python src/data_generator.py
    python src/eda.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: figures are only saved to files
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
FIGURES_DIR = PROJECT_DIR / "figures"

# Progress thresholds (in % of lessons) used for the completion funnel
FUNNEL_STAGES = [
    ("Enrolled", None),
    ("Started (>= 1 lesson)", None),
    ("Reached 25%", 25),
    ("Reached 50%", 50),
    ("Reached 75%", 75),
    ("Completed", None),
]

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 30)


def section(title: str) -> None:
    """Print a section header."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def load_tables() -> dict:
    """Read the three CSV files; exit with a clear message if they are missing."""
    files = {"learners": "learners.csv", "courses": "courses.csv",
             "enrollments": "enrollments.csv"}
    missing = [f for f in files.values() if not (DATA_DIR / f).exists()]
    if missing:
        print(f"Missing files in data/: {', '.join(missing)}. "
              "Run 'python src/data_generator.py' first.")
        sys.exit(1)
    return {
        "learners": pd.read_csv(DATA_DIR / files["learners"], parse_dates=["signup_date"]),
        "courses": pd.read_csv(DATA_DIR / files["courses"]),
        "enrollments": pd.read_csv(DATA_DIR / files["enrollments"],
                                   parse_dates=["enroll_date"]),
    }


def completion_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Number of enrollments and completion rate for each value of `col`."""
    out = (df.groupby(col, observed=True)["completed"]
             .agg(n_enrollments="size", completion_rate="mean")
             .sort_values("completion_rate", ascending=False))
    out["completion_rate"] = out["completion_rate"].round(3)
    return out


def build_funnel(enr: pd.DataFrame) -> pd.DataFrame:
    """Count enrollments reaching each funnel stage."""
    counts = [
        len(enr),
        int((enr["lessons_completed"] >= 1).sum()),
        int((enr["progress_pct"] >= 25).sum()),
        int((enr["progress_pct"] >= 50).sum()),
        int((enr["progress_pct"] >= 75).sum()),
        int((enr["completed"] == 1).sum()),
    ]
    funnel = pd.DataFrame({"stage": [s for s, _ in FUNNEL_STAGES], "n": counts})
    funnel["pct_of_enrolled"] = (funnel["n"] / funnel["n"].iloc[0] * 100).round(1)
    funnel["pct_of_previous"] = (funnel["n"] / funnel["n"].shift(1) * 100).round(1)
    return funnel


def data_quality(tables: dict) -> None:
    """Shape, dtypes, missing values, duplicates and key checks."""
    section("1. SHAPE, DTYPES AND MISSING VALUES")
    for name, df in tables.items():
        print(f"\n--- {name}: {df.shape[0]} rows x {df.shape[1]} columns ---")
        print(df.dtypes.to_string())
        miss = df.isna().sum()
        miss = miss[miss > 0]
        if miss.empty:
            print("Missing values: none")
        else:
            report = pd.DataFrame({"missing": miss,
                                   "pct": (miss / len(df) * 100).round(1)})
            print("Missing values:")
            print(report.to_string())

    section("2. KEY AND CONSISTENCY CHECKS")
    learners, courses, enr = tables["learners"], tables["courses"], tables["enrollments"]
    print("Duplicate learner_id:", int(learners["learner_id"].duplicated().sum()))
    print("Duplicate course_id:", int(courses["course_id"].duplicated().sum()))
    print("Duplicate enrollment_id:", int(enr["enrollment_id"].duplicated().sum()))
    print("Duplicate (learner, course) pairs:",
          int(enr.duplicated(["learner_id", "course_id"]).sum()))
    print("Enrollments with unknown learner_id:",
          int((~enr["learner_id"].isin(learners["learner_id"])).sum()))
    print("Enrollments with unknown course_id:",
          int((~enr["course_id"].isin(courses["course_id"])).sum()))
    print("completed=1 but progress_pct < 100:",
          int(((enr["completed"] == 1) & (enr["progress_pct"] < 100)).sum()))
    print("completed=0 but progress_pct = 100:",
          int(((enr["completed"] == 0) & (enr["progress_pct"] >= 100)).sum()))
    print("n_sessions < first_week_sessions:",
          int((enr["n_sessions"] < enr["first_week_sessions"]).sum()))
    print("dropout_week missing for non-completers:",
          int(((enr["completed"] == 0) & enr["dropout_week"].isna()).sum()))


def descriptive_stats(tables: dict) -> None:
    """Numeric and categorical summaries."""
    section("3. DESCRIPTIVE STATISTICS")
    enr = tables["enrollments"]
    num_cols = ["first_week_sessions", "n_sessions", "lessons_completed",
                "progress_pct", "watch_minutes", "quiz_avg_score", "forum_posts"]
    print("\nEnrollments (numeric):")
    print(enr[num_cols].describe().round(2).T.to_string())
    print("\nOverall completion rate:", round(enr["completed"].mean(), 3))

    print("\nLearners (age):")
    print(tables["learners"]["age"].describe().round(2).to_string())
    for col in ["country", "device", "acquisition_channel", "prior_experience"]:
        print(f"\nLearners by {col} (share):")
        print(tables["learners"][col].value_counts(normalize=True).round(3).to_string())

    print("\nCourses by category and difficulty (count):")
    print(pd.crosstab(tables["courses"]["category"],
                      tables["courses"]["difficulty"]).to_string())


def aggregations(df: pd.DataFrame, funnel: pd.DataFrame) -> pd.DataFrame:
    """Print the key aggregations; return df with a capped first-week column."""
    section("4. AGGREGATIONS")

    print("\n(a) Completion funnel:")
    print(funnel.to_string(index=False))

    print("\n(b) Completion rate by learner segment:")
    for col in ["device", "acquisition_channel", "prior_experience", "country"]:
        print(f"\nBy {col}:")
        print(completion_rate_by(df, col).to_string())

    print("\n(c) Completion rate by course type:")
    for col in ["category", "difficulty", "pricing"]:
        print(f"\nBy {col}:")
        print(completion_rate_by(df, col).to_string())

    print("\n(d) Completion rate by first-week sessions (8 means 8 or more):")
    df = df.assign(first_week_capped=df["first_week_sessions"].clip(upper=8))
    print(completion_rate_by(df, "first_week_capped").sort_index().to_string())

    print("\n(e) Average engagement of completers vs. dropouts:")
    cols = ["first_week_sessions", "n_sessions", "watch_minutes",
            "quiz_avg_score", "forum_posts"]
    print(df.groupby("completed")[cols].mean().round(2).to_string())

    print("\n(f) Dropout week of non-completers (share of dropouts):")
    drops = df[df["completed"] == 0]["dropout_week"]
    print(drops.value_counts(normalize=True).sort_index().round(3).to_string())
    return df


def plot_funnel(funnel: pd.DataFrame) -> None:
    """Horizontal bar chart of the completion funnel."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=funnel, x="n", y="stage", color="#4C72B0", ax=ax)
    for i, row in funnel.iterrows():
        ax.text(row["n"], i, f" {row['pct_of_enrolled']:.1f}%", va="center")
    ax.set_xlim(0, funnel["n"].max() * 1.15)
    ax.set_title("Completion funnel (synthetic data)")
    ax.set_xlabel("Number of enrollments")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "completion_funnel.png", dpi=150)
    plt.close(fig)


def plot_rates(df: pd.DataFrame, cols: list, titles: list, ncols: int,
               filename: str, suptitle: str, figsize: tuple) -> None:
    """Grid of bar charts with the completion rate for each segment column."""
    nrows = -(-len(cols) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    overall = df["completed"].mean()
    for ax, col, title in zip(axes.ravel(), cols, titles):
        rates = completion_rate_by(df, col).reset_index()
        sns.barplot(data=rates, x="completion_rate", y=col, color="#55A868", ax=ax)
        ax.axvline(overall, color="black", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Completion rate")
        ax.set_ylabel("")
        ax.set_xlim(0, 1)
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    fig.suptitle(f"{suptitle} (dashed line = overall rate)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close(fig)


def plot_first_week(df: pd.DataFrame) -> None:
    """Completion rate by number of first-week sessions."""
    rates = (df.groupby("first_week_capped")["completed"].mean()
               .rename("completion_rate").reset_index())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=rates, x="first_week_capped", y="completion_rate",
                color="#C44E52", ax=ax)
    ax.set_title("Completion rate by first-week sessions (synthetic data)")
    ax.set_xlabel("Sessions in the first 7 days (8 = 8 or more)")
    ax.set_ylabel("Completion rate")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "first_week_sessions_vs_completion.png", dpi=150)
    plt.close(fig)


def main() -> None:
    tables = load_tables()
    FIGURES_DIR.mkdir(exist_ok=True)

    data_quality(tables)
    descriptive_stats(tables)

    # One analysis table: enrollments joined with learner and course attributes
    df = (tables["enrollments"]
          .merge(tables["learners"], on="learner_id", how="left")
          .merge(tables["courses"], on="course_id", how="left"))
    df["pricing"] = df["is_free"].map({1: "Free", 0: "Paid"})

    funnel = build_funnel(tables["enrollments"])
    df = aggregations(df, funnel)

    section("5. SAVING FIGURES")
    plot_funnel(funnel)
    plot_rates(df, ["device", "acquisition_channel", "prior_experience", "country"],
               ["Device", "Acquisition channel", "Prior experience", "Country"],
               ncols=2, filename="completion_by_learner_segment.png",
               suptitle="Completion rate by learner segment", figsize=(11, 8))
    plot_rates(df, ["category", "difficulty", "pricing"],
               ["Category", "Difficulty", "Free vs. paid"],
               ncols=3, filename="completion_by_course_type.png",
               suptitle="Completion rate by course type", figsize=(15, 4.5))
    plot_first_week(df)
    for path in sorted(FIGURES_DIR.glob("*.png")):
        print("Saved", path.relative_to(PROJECT_DIR))


if __name__ == "__main__":
    main()

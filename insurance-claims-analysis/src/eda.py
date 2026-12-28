"""Exploratory data analysis of the SYNTHETIC car insurance data.

Reads data/policies.csv and data/claims.csv, prints data quality checks,
descriptive statistics and segment summaries, and saves charts to figures/.

Run from the project root (after python src/data_generator.py):
    python src/eda.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: charts are only saved to files

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
FIGURES_DIR = PROJECT_DIR / "figures"

# Age bands are closed on the left, e.g. the first one covers ages 18 to 24
AGE_BINS = [18, 25, 30, 40, 50, 65, 86]
AGE_LABELS = ["18-24", "25-29", "30-39", "40-49", "50-64", "65-85"]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the policy and claim tables with parsed dates."""
    policies_path = DATA_DIR / "policies.csv"
    claims_path = DATA_DIR / "claims.csv"
    if not policies_path.exists() or not claims_path.exists():
        raise SystemExit("Data files not found. Run first: python src/data_generator.py")

    policies = pd.read_csv(policies_path, parse_dates=["start_date", "end_date"])
    claims = pd.read_csv(claims_path, parse_dates=["claim_date"])
    return policies, claims


def print_header(title: str) -> None:
    """Print a section title."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def print_overview(name: str, table: pd.DataFrame) -> None:
    """Print shape, column types, missing values and descriptive statistics."""
    print_header(f"Overview: {name}")
    print(f"Shape: {table.shape[0]} rows, {table.shape[1]} columns")

    summary = pd.DataFrame(
        {"dtype": table.dtypes.astype(str), "missing": table.isna().sum()}
    )
    print("\nColumn types and missing values:")
    print(summary.to_string())

    print("\nNumeric columns:")
    print(table.select_dtypes("number").describe().T.round(2).to_string())


def print_quality_checks(policies: pd.DataFrame, claims: pd.DataFrame) -> None:
    """Count rows that break the basic integrity rules of the two tables."""
    merged = claims.merge(
        policies[["policy_id", "start_date", "end_date"]], on="policy_id", how="left"
    )
    known_policy = merged["start_date"].notna()
    outside_coverage = known_policy & ~merged["claim_date"].between(
        merged["start_date"], merged["end_date"]
    )

    checks = {
        "duplicate policy_id": policies["policy_id"].duplicated().sum(),
        "duplicate claim_id": claims["claim_id"].duplicated().sum(),
        "claims without a matching policy": (~known_policy).sum(),
        "claims outside the coverage period": outside_coverage.sum(),
        "non-positive claim amounts": (claims["claim_amount"] <= 0).sum(),
        "exposure outside (0, 1]": (
            (policies["exposure_years"] <= 0) | (policies["exposure_years"] > 1)
        ).sum(),
    }

    print_header("Data quality checks (number of problem rows)")
    for check, count in checks.items():
        print(f"  {check:<38}{count}")


def build_policy_view(policies: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    """Add claim count, claim cost, earned premium and age band to each policy."""
    per_policy = claims.groupby("policy_id").agg(
        claim_count=("claim_id", "size"), claim_cost=("claim_amount", "sum")
    )

    # Left join keeps the policies without claims
    view = policies.merge(per_policy, on="policy_id", how="left")
    view["claim_count"] = view["claim_count"].fillna(0).astype(int)
    view["claim_cost"] = view["claim_cost"].fillna(0.0)
    view["earned_premium"] = view["annual_premium"] * view["exposure_years"]
    view["age_band"] = pd.cut(
        view["driver_age"], bins=AGE_BINS, labels=AGE_LABELS, right=False
    )
    return view


def summarise_segment(view: pd.DataFrame, column: str) -> pd.DataFrame:
    """Exposure, claim frequency, severity and loss ratio by one column."""
    table = view.groupby(column, observed=True).agg(
        policies=("policy_id", "size"),
        exposure_years=("exposure_years", "sum"),
        claims=("claim_count", "sum"),
        claim_cost=("claim_cost", "sum"),
        earned_premium=("earned_premium", "sum"),
    )
    table["frequency"] = table["claims"] / table["exposure_years"]
    table["severity"] = table["claim_cost"] / table["claims"].replace(0, np.nan)
    table["loss_ratio"] = table["claim_cost"] / table["earned_premium"]
    return table


def print_aggregations(view: pd.DataFrame, claims: pd.DataFrame) -> None:
    """Print portfolio totals and summaries by segment."""
    exposure = view["exposure_years"].sum()
    n_claims = view["claim_count"].sum()
    total_cost = view["claim_cost"].sum()

    print_header("Portfolio totals")
    print(f"  Exposure (policy years):   {exposure:,.1f}")
    print(f"  Number of claims:          {n_claims:,}")
    print(f"  Claim frequency per year:  {n_claims / exposure:.4f}")
    print(f"  Average claim severity:    {claims['claim_amount'].mean():,.2f}")
    print(f"  Loss ratio:                {total_cost / view['earned_premium'].sum():.3f}")

    print_header("Policies by number of claims")
    print(view["claim_count"].value_counts().sort_index().to_string())

    for column in ["age_band", "region", "vehicle_type", "prior_claims"]:
        print_header(f"Experience by {column}")
        print(summarise_segment(view, column).round(3).to_string())

    print_header("Claim amount by claim type")
    by_type = claims.groupby("claim_type")["claim_amount"].agg(
        ["count", "mean", "median", "max", "sum"]
    )
    by_type["share_of_cost"] = by_type["sum"] / by_type["sum"].sum()
    print(by_type.sort_values("sum", ascending=False).round(3).to_string())


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save a figure to figures/ and close it."""
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path.relative_to(PROJECT_DIR)}")


def plot_frequency(ax: plt.Axes, view: pd.DataFrame, column: str, label: str) -> None:
    """Bar chart of claim frequency by segment with the portfolio average."""
    table = summarise_segment(view, column)
    overall = view["claim_count"].sum() / view["exposure_years"].sum()

    ax.bar(table.index.astype(str), table["frequency"], color="steelblue")
    ax.axhline(overall, color="black", linestyle="--", label="Portfolio average")
    ax.set_title(f"Claim frequency by {label.lower()}")
    ax.set_xlabel(label)
    ax.set_ylabel("Claims per policy year")
    ax.legend()


def make_charts(view: pd.DataFrame, claims: pd.DataFrame) -> None:
    """Create and save all EDA charts."""
    FIGURES_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    print_header("Charts")

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_frequency(ax, view, "age_band", "Driver age")
    save_figure(fig, "frequency_by_driver_age.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    plot_frequency(axes[0], view, "region", "Region")
    plot_frequency(axes[1], view, "vehicle_type", "Vehicle type")
    save_figure(fig, "frequency_by_region_and_vehicle.png")

    # Claim amounts are strongly skewed, so a logarithmic axis is used
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=claims, x="claim_amount", log_scale=True, bins=40, ax=ax)
    ax.set_title("Distribution of claim amounts (log scale)")
    ax.set_xlabel("Claim amount")
    ax.set_ylabel("Number of claims")
    save_figure(fig, "claim_amount_distribution.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    order = claims.groupby("claim_type")["claim_amount"].median().sort_values().index
    sns.boxplot(data=claims, x="claim_amount", y="claim_type", order=order, ax=ax)
    ax.set_xscale("log")
    ax.set_title("Claim amount by claim type (log scale)")
    ax.set_xlabel("Claim amount")
    ax.set_ylabel("Claim type")
    save_figure(fig, "claim_amount_by_type.png")


def main() -> None:
    """Run the full exploratory analysis."""
    policies, claims = load_data()
    print("Exploratory data analysis (synthetic data)")

    print_overview("policies", policies)
    print_overview("claims", claims)

    print_header("Category counts")
    for column in ["region", "vehicle_type"]:
        print(f"\n{policies[column].value_counts().to_string()}")
    print(f"\n{claims['claim_type'].value_counts().to_string()}")

    print_quality_checks(policies, claims)

    view = build_policy_view(policies, claims)
    print_aggregations(view, claims)
    make_charts(view, claims)


if __name__ == "__main__":
    main()

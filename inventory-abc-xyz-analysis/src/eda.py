"""Exploratory data analysis for the SYNTHETIC inventory data.

Loads data/products.csv and data/monthly_sales.csv, prints shape, dtypes, missing
values, descriptive statistics and a few aggregations, and saves charts to figures/.

Run from the project root:  python src/eda.py
(run  python src/data_generator.py  first to create the CSV files)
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
FIG_DIR = PROJECT_DIR / "figures"

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def section(title: str) -> None:
    """Print a section header."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both CSV tables; fail with a clear message if they are missing."""
    products_path = DATA_DIR / "products.csv"
    sales_path = DATA_DIR / "monthly_sales.csv"
    for path in (products_path, sales_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python src/data_generator.py")
    products = pd.read_csv(products_path)
    sales = pd.read_csv(sales_path, parse_dates=["month"])
    return products, sales


def basic_overview(name: str, df: pd.DataFrame) -> None:
    """Print shape, dtypes, missing values and descriptive statistics of a table."""
    section(f"Overview: {name}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nData types:")
    print(df.dtypes.to_string())
    print("\nMissing values per column:")
    print(df.isna().sum().to_string())
    print("\nDescriptive statistics (numeric columns):")
    print(df.describe().round(2).to_string())


def data_quality_checks(products: pd.DataFrame, sales: pd.DataFrame) -> None:
    """Print simple integrity checks: duplicates, negatives, orphans, zero months."""
    section("Data quality checks")
    print(f"Duplicate SKU ids in products: {products['sku_id'].duplicated().sum()}")
    print(f"Duplicate (sku_id, month) rows in sales: "
          f"{sales.duplicated(['sku_id', 'month']).sum()}")
    print(f"Negative units_sold rows: {(sales['units_sold'] < 0).sum()}")
    print(f"Negative revenue rows: {(sales['revenue'] < 0).sum()}")
    print(f"Sales rows with SKU missing in products: "
          f"{(~sales['sku_id'].isin(products['sku_id'])).sum()}")
    print(f"Months covered: {sales['month'].nunique()} "
          f"({sales['month'].min().date()} to {sales['month'].max().date()})")
    zero_rows = sales["units_sold"] == 0
    print(f"Zero-sales SKU-months: {zero_rows.sum()} "
          f"({zero_rows.mean():.1%} of rows), across "
          f"{sales.loc[zero_rows, 'sku_id'].nunique()} SKUs")


def build_sku_summary(products: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales per SKU and join with product master data."""
    agg = sales.groupby("sku_id").agg(
        total_units=("units_sold", "sum"),
        total_revenue=("revenue", "sum"),
        mean_monthly_units=("units_sold", "mean"),
        std_monthly_units=("units_sold", "std"),
    ).reset_index()
    # Coefficient of variation of monthly demand (NaN when mean demand is zero)
    agg["cv"] = agg["std_monthly_units"] / agg["mean_monthly_units"].replace(0, np.nan)

    summary = products.merge(agg, on="sku_id", how="left")
    # Stock cover: how many months of average demand the current stock lasts
    summary["stock_cover_months"] = (
        summary["current_stock"] / summary["mean_monthly_units"].replace(0, np.nan)
    )
    return summary


def aggregations(summary: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Print the key aggregations; return the SKU table sorted by revenue with cum. share."""
    section("Aggregation 1: revenue and units by category")
    by_cat = summary.groupby("category").agg(
        skus=("sku_id", "count"),
        total_units=("total_units", "sum"),
        total_revenue=("total_revenue", "sum"),
        avg_lead_time_days=("lead_time_days", "mean"),
        median_cv=("cv", "median"),
    )
    by_cat["revenue_share"] = by_cat["total_revenue"] / by_cat["total_revenue"].sum()
    print(by_cat.sort_values("total_revenue", ascending=False).round(3).to_string())

    section("Aggregation 2: revenue concentration (Pareto)")
    ranked = summary.sort_values("total_revenue", ascending=False).reset_index(drop=True)
    ranked["cum_revenue_share"] = ranked["total_revenue"].cumsum() / ranked["total_revenue"].sum()
    ranked["sku_rank_share"] = (ranked.index + 1) / len(ranked)
    for top in (0.1, 0.2, 0.5):
        n_top = int(round(top * len(ranked)))
        share = ranked.loc[n_top - 1, "cum_revenue_share"]
        print(f"Top {top:.0%} of SKUs ({n_top}) generate {share:.1%} of total revenue")
    for threshold in (0.8, 0.95):
        n_needed = int((ranked["cum_revenue_share"] < threshold).sum() + 1)
        print(f"{n_needed} SKUs are needed to reach {threshold:.0%} of revenue")

    section("Aggregation 3: total monthly revenue and units")
    monthly = sales.groupby("month").agg(
        revenue=("revenue", "sum"), units=("units_sold", "sum")
    )
    print(monthly.round(0).to_string())
    by_year = sales.assign(year=sales["month"].dt.year).groupby("year")["revenue"].sum()
    print("\nRevenue by year:")
    print(by_year.round(0).to_string())

    section("Aggregation 4: demand variability (CV of monthly units)")
    print(summary["cv"].describe().round(3).to_string())
    bins = pd.cut(summary["cv"], [0, 0.25, 0.5, 1.0, np.inf],
                  labels=["<=0.25", "0.25-0.5", "0.5-1.0", ">1.0"])
    print("\nSKU count by CV band:")
    print(bins.value_counts().sort_index().to_string())

    section("Aggregation 5: stock cover vs lead time")
    summary = summary.copy()
    summary["lead_time_months"] = summary["lead_time_days"] / 30.0
    low_cover = summary["stock_cover_months"] < summary["lead_time_months"]
    print(summary["stock_cover_months"].describe().round(2).to_string())
    print(f"\nSKUs whose stock covers less than their lead time demand: "
          f"{low_cover.sum()} of {len(summary)} ({low_cover.mean():.1%})")
    print("\nShare of such SKUs by category:")
    print(low_cover.groupby(summary["category"]).mean().round(3).to_string())

    return ranked


def save_charts(summary: pd.DataFrame, ranked: pd.DataFrame, sales: pd.DataFrame) -> None:
    """Create and save the EDA charts to figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Pareto curve of cumulative revenue share
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ranked["sku_rank_share"] * 100, ranked["cum_revenue_share"] * 100, color="tab:blue")
    ax.axhline(80, color="grey", linestyle="--", linewidth=1)
    ax.axhline(95, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel("Share of SKUs, ranked by revenue (%)")
    ax.set_ylabel("Cumulative share of revenue (%)")
    ax.set_title("Revenue concentration (synthetic data)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "revenue_pareto.png", dpi=120)
    plt.close(fig)

    # 2. Total monthly revenue over time
    monthly = sales.groupby("month")["revenue"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.lineplot(data=monthly, x="month", y="revenue", marker="o", ax=ax)
    ax.set_xlabel("Month")
    ax.set_ylabel("Total revenue")
    ax.set_title("Total monthly revenue (synthetic data)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "monthly_revenue.png", dpi=120)
    plt.close(fig)

    # 3. Distribution of the coefficient of variation
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(summary["cv"].dropna(), bins=30, ax=ax, color="tab:orange")
    ax.set_xlabel("Coefficient of variation of monthly units")
    ax.set_ylabel("Number of SKUs")
    ax.set_title("Demand variability per SKU (synthetic data)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cv_distribution.png", dpi=120)
    plt.close(fig)

    # 4. Revenue per SKU by category (log scale because of the heavy tail)
    fig, ax = plt.subplots(figsize=(8, 5))
    positive = summary[summary["total_revenue"] > 0]
    sns.boxplot(data=positive, x="category", y="total_revenue", ax=ax)
    ax.set_yscale("log")
    ax.set_xlabel("Category")
    ax.set_ylabel("Total revenue per SKU (log scale)")
    ax.set_title("SKU revenue by category (synthetic data)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "revenue_by_category.png", dpi=120)
    plt.close(fig)

    print(f"\nSaved 4 charts to {FIG_DIR}")


def main() -> None:
    products, sales = load_data()
    basic_overview("products", products)
    basic_overview("monthly_sales", sales)
    data_quality_checks(products, sales)

    summary = build_sku_summary(products, sales)
    ranked = aggregations(summary, sales)
    save_charts(summary, ranked, sales)


if __name__ == "__main__":
    main()

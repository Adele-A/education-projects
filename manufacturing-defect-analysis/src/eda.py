"""Exploratory data analysis for the SYNTHETIC manufacturing defect project.

Run from the project root:
    python src/eda.py

Reads data/production_batches.csv and data/defects.csv (create them first with
python src/data_generator.py), prints a data-quality and descriptive summary,
and saves charts to figures/.

All data is synthetic; every number printed here comes from the actual files.
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")  # non-interactive backend, no display needed
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
FIG_DIR = PROJECT_DIR / "figures"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both CSV tables; exit with a clear message if they are missing."""
    batches_path = DATA_DIR / "production_batches.csv"
    defects_path = DATA_DIR / "defects.csv"
    if not batches_path.exists() or not defects_path.exists():
        sys.exit("Data files not found. Run: python src/data_generator.py")
    batches = pd.read_csv(batches_path, parse_dates=["production_date"])
    defects = pd.read_csv(defects_path)
    return batches, defects


def overview(name: str, df: pd.DataFrame) -> None:
    """Print shape, dtypes and missing values of a table."""
    print(f"\n=== {name} ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nData types:")
    print(df.dtypes.to_string())
    print("\nMissing values per column:")
    print(df.isna().sum().to_string())
    print(f"\nDuplicate rows: {df.duplicated().sum()}")


def descriptive_stats(batches: pd.DataFrame, defects: pd.DataFrame) -> None:
    """Print descriptive statistics for numeric columns."""
    print("\n=== Descriptive statistics: production_batches ===")
    num_cols = ["units_inspected", "defects_count", "defect_rate",
                "temperature_c", "pressure_bar", "avg_diameter_mm"]
    print(batches[num_cols].describe().round(4).to_string())

    print("\n=== Descriptive statistics: defects ===")
    print(defects[["repair_cost_usd"]].describe().round(2).to_string())

    # Overall pooled defect rate (total defects / total units inspected)
    overall = batches["defects_count"].sum() / batches["units_inspected"].sum()
    print(f"\nOverall pooled defect rate: {overall:.4f}")


def pooled_rate_by(batches: pd.DataFrame, col: str) -> pd.DataFrame:
    """Pooled defect rate and batch count for each level of a factor."""
    grouped = batches.groupby(col).agg(
        batches=("batch_id", "count"),
        units=("units_inspected", "sum"),
        defects=("defects_count", "sum"),
    )
    grouped["defect_rate"] = grouped["defects"] / grouped["units"]
    return grouped.sort_values("defect_rate", ascending=False)


def aggregations(batches: pd.DataFrame, defects: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Print the key aggregations and return the factor tables for plotting."""
    tables = {}
    for col in ["machine_id", "shift", "supplier"]:
        tables[col] = pooled_rate_by(batches, col)
        print(f"\n=== Pooled defect rate by {col} ===")
        print(tables[col].round(4).to_string())

    # Operators: show only the highest and lowest rates to keep output short
    ops = pooled_rate_by(batches, "operator_id")
    print("\n=== Pooled defect rate by operator (top 5 and bottom 3) ===")
    print(pd.concat([ops.head(5), ops.tail(3)]).round(4).to_string())

    # Defect types: counts, share and cost
    by_type = defects.groupby("defect_type").agg(
        defects=("defect_id", "count"),
        total_cost_usd=("repair_cost_usd", "sum"),
        avg_cost_usd=("repair_cost_usd", "mean"),
    )
    by_type["share"] = by_type["defects"] / by_type["defects"].sum()
    by_type = by_type.sort_values("defects", ascending=False)
    tables["defect_type"] = by_type
    print("\n=== Defects by type (count, share, cost) ===")
    print(by_type.round(3).to_string())

    # Referential integrity between the tables
    orphan = (~defects["batch_id"].isin(batches["batch_id"])).sum()
    mismatch = (
        defects.groupby("batch_id").size()
        .reindex(batches["batch_id"], fill_value=0)
        .to_numpy() != batches["defects_count"].to_numpy()
    ).sum()
    print(f"\nDefects with unknown batch_id: {orphan}")
    print(f"Batches where defect rows != defects_count: {mismatch}")
    return tables


def plot_rate_over_time(batches: pd.DataFrame) -> None:
    """Weekly pooled defect rate over time."""
    weekly = (
        batches.set_index("production_date")
        .resample("W")[["defects_count", "units_inspected"]].sum()
    )
    weekly["defect_rate"] = weekly["defects_count"] / weekly["units_inspected"]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(weekly.index, weekly["defect_rate"], marker="o", markersize=3)
    ax.set_title("Weekly pooled defect rate (synthetic data)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Defect rate")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "defect_rate_over_time.png", dpi=120)
    plt.close(fig)


def plot_rate_by_factors(tables: dict[str, pd.DataFrame]) -> None:
    """Bar charts of the pooled defect rate by machine, shift and supplier."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, col in zip(axes, ["machine_id", "shift", "supplier"]):
        data = tables[col].reset_index()
        sns.barplot(data=data, x=col, y="defect_rate", ax=ax, color="steelblue")
        ax.set_title(f"By {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Defect rate")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Pooled defect rate by factor (synthetic data)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "defect_rate_by_factor.png", dpi=120)
    plt.close(fig)


def plot_defect_types(tables: dict[str, pd.DataFrame]) -> None:
    """Bar chart of defect counts by type (sorted, Pareto-style order)."""
    data = tables["defect_type"].reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=data, x="defect_type", y="defects", ax=ax, color="indianred")
    ax.set_title("Defects by type (synthetic data)")
    ax.set_xlabel("Defect type")
    ax.set_ylabel("Number of defects")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "defects_by_type.png", dpi=120)
    plt.close(fig)


def plot_temperature_vs_rate(batches: pd.DataFrame) -> None:
    """Defect rate by temperature bin (batch-level data pooled within bins)."""
    df = batches.copy()
    df["temp_bin"] = pd.cut(df["temperature_c"], bins=[0, 195, 198, 200, 202, 205, 300])
    binned = df.groupby("temp_bin", observed=True).agg(
        defects=("defects_count", "sum"), units=("units_inspected", "sum")
    )
    binned["defect_rate"] = binned["defects"] / binned["units"]

    print("\n=== Pooled defect rate by temperature bin ===")
    print(binned.round(4).to_string())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(binned.index.astype(str), binned["defect_rate"], color="darkorange")
    ax.set_title("Defect rate by process temperature bin (synthetic data)")
    ax.set_xlabel("Temperature bin (deg C)")
    ax.set_ylabel("Defect rate")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "defect_rate_by_temperature.png", dpi=120)
    plt.close(fig)


def main() -> None:
    """Run the full EDA: print summaries and save charts to figures/."""
    sns.set_theme(style="whitegrid")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    batches, defects = load_data()
    overview("production_batches", batches)
    overview("defects", defects)
    descriptive_stats(batches, defects)
    tables = aggregations(batches, defects)

    plot_rate_over_time(batches)
    plot_rate_by_factors(tables)
    plot_defect_types(tables)
    plot_temperature_vs_rate(batches)
    print(f"\nCharts saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()

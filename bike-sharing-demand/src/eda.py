"""Exploratory data analysis for the SYNTHETIC bike rentals dataset.

Loads data/bike_rentals.csv (produced by src/data_generator.py), prints
shape, dtypes, missing values, descriptive statistics and several
aggregations, and saves charts to figures/.

Run from the project root:
    python src/eda.py
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend, no display needed
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "bike_rentals.csv"
FIGURES_DIR = PROJECT_DIR / "figures"

WEATHER_ORDER = ["clear", "cloudy", "light_rain", "heavy_rain"]
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the rentals CSV and parse the datetime column.

    Args:
        path: Location of the CSV file.

    Returns:
        DataFrame with ``datetime`` converted to pandas timestamps.

    Raises:
        FileNotFoundError: If the CSV does not exist yet.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python src/data_generator.py` first."
        )
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def print_overview(df: pd.DataFrame) -> None:
    """Print shape, dtypes, missing values, duplicates and descriptive stats.

    Args:
        df: The rentals table.
    """
    print("=== SHAPE ===")
    print(f"{df.shape[0]} rows x {df.shape[1]} columns")

    print("\n=== DTYPES ===")
    print(df.dtypes.to_string())

    print("\n=== MISSING VALUES PER COLUMN ===")
    print(df.isna().sum().to_string())

    print("\n=== DATA QUALITY CHECKS ===")
    print(f"Duplicate record_id values: {df['record_id'].duplicated().sum()}")
    print(f"Duplicate timestamps: {df['datetime'].duplicated().sum()}")
    gaps = df["datetime"].diff().dropna().value_counts()
    print("Distinct gaps between consecutive rows:")
    print(gaps.to_string())
    mismatch = (df["casual"] + df["registered"] != df["total_rentals"]).sum()
    print(f"Rows where casual + registered != total_rentals: {mismatch}")

    print("\n=== DESCRIPTIVE STATISTICS (numeric) ===")
    numeric_cols = ["temperature_c", "feels_like_c", "humidity_pct",
                    "wind_speed_kmh", "casual", "registered", "total_rentals"]
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(df[numeric_cols].describe().round(2).to_string())

    print("\n=== CATEGORY COUNTS ===")
    for col in ["season", "weather", "weekday"]:
        print(f"\n{col}:")
        print(df[col].value_counts().to_string())

    mean = df["total_rentals"].mean()
    var = df["total_rentals"].var()
    print(f"\nTotal rentals: mean = {mean:.2f}, variance = {var:.2f} "
          f"(variance/mean = {var / mean:.2f})")


def print_aggregations(df: pd.DataFrame) -> None:
    """Print aggregations of demand by hour, day type, weather, month, weekday.

    Args:
        df: The rentals table.
    """
    print("\n=== AVERAGE RENTALS BY HOUR AND DAY TYPE ===")
    by_hour = (df.pivot_table(index="hour", columns="working_day",
                              values="total_rentals", aggfunc="mean")
               .rename(columns={0: "non_working", 1: "working"}))
    print(by_hour.round(1).to_string())

    print("\n=== RENTALS BY WEATHER ===")
    by_weather = (df.groupby("weather")["total_rentals"]
                  .agg(["count", "mean", "median"])
                  .reindex(WEATHER_ORDER))
    print(by_weather.round(1).to_string())

    print("\n=== RENTALS BY MONTH ===")
    by_month = df.groupby("month")["total_rentals"].agg(["count", "mean", "sum"])
    print(by_month.round(1).to_string())

    print("\n=== AVERAGE RENTALS BY WEEKDAY ===")
    by_weekday = (df.groupby("weekday")[["casual", "registered", "total_rentals"]]
                  .mean().reindex(WEEKDAY_ORDER))
    print(by_weekday.round(1).to_string())

    print("\n=== AVERAGE RENTALS BY FEELS-LIKE TEMPERATURE BAND ===")
    bands = pd.cut(df["feels_like_c"], bins=[-20, 5, 10, 15, 20, 25, 30, 50])
    by_temp = df.groupby(bands, observed=True)["total_rentals"].agg(["count", "mean"])
    print(by_temp.round(1).to_string())

    print("\n=== CORRELATION WITH total_rentals (numeric features) ===")
    corr_cols = ["hour", "temperature_c", "feels_like_c", "humidity_pct",
                 "wind_speed_kmh", "is_weekend", "is_holiday", "working_day"]
    corr = df[corr_cols + ["total_rentals"]].corr()["total_rentals"].drop("total_rentals")
    print(corr.round(3).sort_values(ascending=False).to_string())


def plot_hourly_profile(df: pd.DataFrame) -> None:
    """Save the average hourly demand profile for working vs non-working days.

    Args:
        df: The rentals table.
    """
    data = df.assign(day_type=df["working_day"].map({1: "Working day",
                                                     0: "Weekend / holiday"}))
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.lineplot(data=data, x="hour", y="total_rentals", hue="day_type",
                 estimator="mean", errorbar=None, marker="o", ax=ax)
    ax.set_title("Average hourly rentals by day type (synthetic data)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average total rentals")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(title="")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hourly_profile.png", dpi=120)
    plt.close(fig)


def plot_weather_effect(df: pd.DataFrame) -> None:
    """Save a box plot of rentals by weather and a scatter against temperature.

    Args:
        df: The rentals table.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.boxplot(data=df, x="weather", y="total_rentals", order=WEATHER_ORDER,
                ax=axes[0])
    axes[0].set_title("Hourly rentals by weather")
    axes[0].set_xlabel("Weather")
    axes[0].set_ylabel("Total rentals per hour")

    sample = df.sample(n=min(2000, len(df)), random_state=42)
    sns.scatterplot(data=sample, x="feels_like_c", y="total_rentals",
                    hue="weather", hue_order=WEATHER_ORDER, alpha=0.5,
                    s=18, ax=axes[1])
    axes[1].set_title("Rentals vs feels-like temperature (random sample)")
    axes[1].set_xlabel("Feels-like temperature (°C)")
    axes[1].set_ylabel("Total rentals per hour")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "weather_effect.png", dpi=120)
    plt.close(fig)


def plot_distribution_and_trend(df: pd.DataFrame) -> None:
    """Save the target distribution and the daily total rentals over time.

    Args:
        df: The rentals table.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(df["total_rentals"], bins=40, ax=axes[0])
    axes[0].set_title("Distribution of hourly total rentals")
    axes[0].set_xlabel("Total rentals per hour")
    axes[0].set_ylabel("Number of hours")

    daily = df.set_index("datetime")["total_rentals"].resample("D").sum()
    axes[1].plot(daily.index, daily.values, linewidth=1, label="Daily total")
    axes[1].plot(daily.index, daily.rolling(7, min_periods=1).mean().values,
                 linewidth=2, label="7-day rolling mean")
    axes[1].set_title("Daily total rentals over time")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Total rentals per day")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "distribution_and_trend.png", dpi=120)
    plt.close(fig)


def main() -> None:
    """Run the full EDA: print summaries and save charts to figures/."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    df = load_data()
    print_overview(df)
    print_aggregations(df)
    plot_hourly_profile(df)
    plot_weather_effect(df)
    plot_distribution_and_trend(df)
    print(f"\nSaved charts to {FIGURES_DIR}")


if __name__ == "__main__":
    main()

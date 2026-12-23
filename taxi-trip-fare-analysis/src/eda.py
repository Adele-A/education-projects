"""Exploratory data analysis of the SYNTHETIC taxi trip data.

Prints data checks and aggregations, and saves PNG charts to figures/.
Run src/data_generator.py first, then from the project root: python src/eda.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: charts are only written to files

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
FIGURES_DIR = PROJECT_DIR / "figures"

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
NUMERIC_COLUMNS = ["passenger_count", "trip_distance_km", "duration_min",
                   "fare_amount", "tip_amount"]


def load_data():
    """Load the trip and zone tables written by the data generator."""
    trips_path = DATA_DIR / "trips.csv"
    zones_path = DATA_DIR / "zones.csv"
    if not trips_path.exists() or not zones_path.exists():
        raise SystemExit("Data files not found. Run: python src/data_generator.py")
    trips = pd.read_csv(trips_path, parse_dates=["pickup_datetime"])
    zones = pd.read_csv(zones_path)
    return trips, zones


def add_features(trips, zones):
    """Return a copy of trips with zone and time columns used in the analysis."""
    zone_lookup = zones.set_index("zone_id")
    df = trips.copy()

    df["pickup_zone"] = df["pickup_zone_id"].map(zone_lookup["zone_name"])
    pickup_type = df["pickup_zone_id"].map(zone_lookup["zone_type"])
    dropoff_type = df["dropoff_zone_id"].map(zone_lookup["zone_type"])
    is_airport = (pickup_type == "airport") | (dropoff_type == "airport")
    df["route_type"] = is_airport.map({True: "airport", False: "city"})

    df["hour"] = df["pickup_datetime"].dt.hour
    df["weekday"] = df["pickup_datetime"].dt.dayofweek  # 0 = Monday
    df["day_type"] = (df["weekday"] >= 5).map({True: "weekend", False: "weekday"})
    df["weather"] = df["is_rainy"].map({1: "rainy", 0: "dry"})

    # Derived from post-trip values: for description only, not for prediction
    df["speed_kmh"] = df["trip_distance_km"] / (df["duration_min"] / 60)
    return df


def print_section(title, content):
    """Print a titled block of output."""
    print(f"\n=== {title} ===")
    print(content)


def print_overview(name, table):
    """Print shape, dtypes, missing values and duplicate rows of a table."""
    print_section(f"{name}: shape (rows, columns)", table.shape)
    print_section(f"{name}: dtypes", table.dtypes.to_string())
    print_section(f"{name}: missing values", table.isna().sum().to_string())
    print_section(f"{name}: duplicate rows", table.duplicated().sum())


def summarize(df, by):
    """Trip count and typical fare, distance, duration and speed per group."""
    return df.groupby(by).agg(
        trips=("trip_id", "size"),
        median_fare=("fare_amount", "median"),
        median_distance_km=("trip_distance_km", "median"),
        median_duration_min=("duration_min", "median"),
        median_speed_kmh=("speed_kmh", "median"),
    ).round(2)


def print_aggregations(df):
    """Print the main grouped views of the data."""
    by_zone = summarize(df, "pickup_zone").sort_values("trips", ascending=False)
    print_section("By pickup zone", by_zone.to_string())
    print_section("By day type and hour",
                  summarize(df, ["day_type", "hour"]).to_string())

    by_weekday = summarize(df, "weekday")
    by_weekday.index = by_weekday.index.map(dict(enumerate(WEEKDAYS)))
    print_section("By weekday", by_weekday.to_string())

    print_section("Airport vs city routes",
                  summarize(df, "route_type").to_string())
    # Trip mix can differ between groups, so this is not a controlled comparison
    print_section("Rainy vs dry days", summarize(df, "weather").to_string())


def save_figure(fig, filename):
    """Save a figure to figures/ and close it."""
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT_DIR)}")


def plot_distributions(df):
    """Histograms of fare, distance and duration."""
    panels = [
        ("fare_amount", "Fare (currency units)"),
        ("trip_distance_km", "Distance (km)"),
        ("duration_min", "Duration (min)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (column, label) in zip(axes, panels):
        sns.histplot(data=df, x=column, bins=40, ax=ax)
        ax.set_xlabel(label)
        ax.set_ylabel("Trips")
    fig.suptitle("Trip distributions (synthetic data)")
    save_figure(fig, "distributions.png")


def plot_hourly_patterns(df):
    """Demand share and median speed by hour, weekdays against weekends."""
    hourly = df.groupby(["day_type", "hour"]).agg(
        trips=("trip_id", "size"),
        median_speed=("speed_kmh", "median"),
    ).reset_index()
    # Shares make the two day types comparable despite different day counts
    totals = hourly.groupby("day_type")["trips"].transform("sum")
    hourly["share_pct"] = hourly["trips"] / totals * 100

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    panels = [("share_pct", "Share of trips (%)"),
              ("median_speed", "Median speed (km/h)")]
    for ax, (column, label) in zip(axes, panels):
        sns.lineplot(data=hourly, x="hour", y=column, hue="day_type",
                     marker="o", ax=ax)
        ax.set_ylabel(label)
        ax.legend(title="Day type")
    axes[1].set_xlabel("Pickup hour")
    axes[1].set_xticks(range(24))
    fig.suptitle("Demand and speed by hour (synthetic data)")
    save_figure(fig, "hourly_patterns.png")


def plot_demand_heatmap(df):
    """Trip counts for every weekday and hour combination."""
    counts = pd.crosstab(df["weekday"], df["hour"])
    counts = counts.reindex(index=range(7), columns=range(24), fill_value=0)
    counts.index = WEEKDAYS

    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.heatmap(counts, cmap="viridis", cbar_kws={"label": "Trips"}, ax=ax)
    ax.set_xlabel("Pickup hour")
    ax.set_ylabel("Weekday")
    ax.set_title("Trips by weekday and hour (synthetic data)")
    save_figure(fig, "demand_heatmap.png")


def plot_zone_patterns(df):
    """Median fare and duration by pickup zone, ordered by median fare."""
    order = (df.groupby("pickup_zone")["fare_amount"].median()
             .sort_values(ascending=False).index)
    panels = [("fare_amount", "Median fare (currency units)"),
              ("duration_min", "Median duration (min)")]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, (column, label) in zip(axes, panels):
        medians = df.groupby("pickup_zone")[column].median().reindex(order)
        ax.barh(medians.index, medians.to_numpy())
        ax.set_xlabel(label)
    axes[0].invert_yaxis()  # highest fare on top (axis is shared)
    fig.suptitle("Fare and duration by pickup zone (synthetic data)")
    save_figure(fig, "zone_patterns.png")


def main():
    """Run the data checks, aggregations and charts."""
    trips, zones = load_data()
    print("Note: all data is synthetic.")
    print_overview("trips", trips)
    print_overview("zones", zones)

    print_section("Numeric columns: descriptive statistics",
                  trips[NUMERIC_COLUMNS].describe().round(2).to_string())
    print_section("Payment type: share of trips (%)",
                  (trips["payment_type"].value_counts(normalize=True) * 100)
                  .round(1).to_string())

    df = add_features(trips, zones)
    print_aggregations(df)

    FIGURES_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    print()
    plot_distributions(df)
    plot_hourly_patterns(df)
    plot_demand_heatmap(df)
    plot_zone_patterns(df)


if __name__ == "__main__":
    main()

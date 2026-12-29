"""Exploratory data analysis of the SYNTHETIC ad campaign data.

Reads data/touchpoints.csv and data/conversions.csv, prints data quality checks,
descriptive statistics and aggregations, and saves charts to figures/.

Run from the project root (after python src/data_generator.py):
    python src/eda.py
"""
import matplotlib

matplotlib.use("Agg")  # draw to files only, no display needed

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_generator import CHANNELS, DATA_DIR, PROJECT_DIR

FIGURES_DIR = PROJECT_DIR / "figures"
ONE_DAY = pd.Timedelta(days=1)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the two CSV files with parsed timestamps."""
    paths = [DATA_DIR / "touchpoints.csv", DATA_DIR / "conversions.csv"]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(
            f"Missing files in data/: {', '.join(missing)}. "
            "Run python src/data_generator.py first."
        )
    touchpoints = pd.read_csv(paths[0], parse_dates=["timestamp"])
    conversions = pd.read_csv(paths[1], parse_dates=["conversion_timestamp"])
    return touchpoints, conversions


def build_user_journeys(touchpoints: pd.DataFrame, conversions: pd.DataFrame) -> pd.DataFrame:
    """Return one row per user describing the journey and its outcome."""
    ordered = touchpoints.sort_values(["user_id", "timestamp", "touchpoint_id"])
    users = ordered.groupby("user_id", as_index=False).agg(
        n_touches=("channel", "size"),
        first_channel=("channel", "first"),
        last_channel=("channel", "last"),
        first_touch=("timestamp", "min"),
        last_touch=("timestamp", "max"),
        journey_cost=("cost", "sum"),
    )
    users = users.merge(
        conversions[["user_id", "conversion_timestamp", "revenue"]],
        on="user_id",
        how="left",
        validate="one_to_one",
    )
    users["converted"] = users["conversion_timestamp"].notna()
    users["days_from_first_touch"] = (users["conversion_timestamp"] - users["first_touch"]) / ONE_DAY
    users["days_from_last_touch"] = (users["conversion_timestamp"] - users["last_touch"]) / ONE_DAY
    return users


def print_section(title: str) -> None:
    """Print a section header."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def print_overview(name: str, table: pd.DataFrame) -> None:
    """Print shape, dtypes and missing values of one table."""
    print_section(f"Overview: {name}")
    print(f"Shape: {table.shape[0]} rows, {table.shape[1]} columns")
    print("\nData types:")
    print(table.dtypes.to_string())
    print("\nMissing values:")
    print(table.isna().sum().to_string())


def print_quality_checks(
    touchpoints: pd.DataFrame, conversions: pd.DataFrame, users: pd.DataFrame
) -> None:
    """Print counts of rows that break the rules in data_description.md."""
    checks = {
        "Duplicate touchpoint_id": touchpoints["touchpoint_id"].duplicated().sum(),
        "Duplicate conversion_id": conversions["conversion_id"].duplicated().sum(),
        "Users with more than one conversion": conversions["user_id"].duplicated().sum(),
        "Conversions without any touchpoint": (
            ~conversions["user_id"].isin(touchpoints["user_id"])
        ).sum(),
        "Unknown channel names": (~touchpoints["channel"].isin(CHANNELS)).sum(),
        "Negative costs": (touchpoints["cost"] < 0).sum(),
        "Non-positive revenue": (conversions["revenue"] <= 0).sum(),
        "Conversions not after the last touch": (users["days_from_last_touch"] <= 0).sum(),
    }
    print_section("Data quality checks (number of offending rows)")
    for label, count in checks.items():
        print(f"{label:<40}{count}")


def print_statistics(
    touchpoints: pd.DataFrame, conversions: pd.DataFrame, users: pd.DataFrame
) -> None:
    """Print key descriptive statistics."""
    print_section("Descriptive statistics")
    print(f"Touchpoints: {touchpoints['timestamp'].min()} to {touchpoints['timestamp'].max()}")
    print(
        f"Conversions: {conversions['conversion_timestamp'].min()} "
        f"to {conversions['conversion_timestamp'].max()}"
    )
    print(f"\nUsers: {len(users)}")
    print(f"Converting users: {users['converted'].sum()}")
    print(f"Overall conversion rate: {users['converted'].mean():.1%}")
    print(f"Total cost: {touchpoints['cost'].sum():,.2f} USD")
    print(f"Total revenue: {conversions['revenue'].sum():,.2f} USD")

    print("\nTouchpoint cost and conversion revenue (USD):")
    money = pd.concat([touchpoints["cost"], conversions["revenue"]], axis=1)
    print(money.describe().round(2).to_string())

    print("\nJourney length and time to conversion (days, converting users only):")
    columns = ["n_touches", "days_from_first_touch", "days_from_last_touch"]
    print(users[columns].describe().round(2).to_string())


def summarize_channels(touchpoints: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    """Aggregate volume, reach, cost and conversion rate by channel."""
    summary = touchpoints.groupby("channel").agg(
        touches=("touchpoint_id", "size"),
        users_reached=("user_id", "nunique"),
        total_cost=("cost", "sum"),
        avg_cost=("cost", "mean"),
    )
    summary["touch_share"] = summary["touches"] / summary["touches"].sum()

    # Conversion rate of users who saw the channel at least once (not attribution)
    reach = touchpoints[["user_id", "channel"]].drop_duplicates()
    reach = reach.merge(users[["user_id", "converted"]], on="user_id")
    summary["conv_rate_reached"] = reach.groupby("channel")["converted"].mean()
    return summary.reindex(CHANNELS)


def summarize_positions(users: pd.DataFrame) -> pd.DataFrame:
    """Share of journeys that start and end with each channel.

    A single-touch journey counts both as a first and as a last touch.
    """
    converters = users[users["converted"]]
    shares = pd.DataFrame(
        {
            "first_all": users["first_channel"].value_counts(normalize=True),
            "last_all": users["last_channel"].value_counts(normalize=True),
            "first_converters": converters["first_channel"].value_counts(normalize=True),
            "last_converters": converters["last_channel"].value_counts(normalize=True),
        }
    )
    return shares.reindex(CHANNELS).fillna(0)


def summarize_journey_length(users: pd.DataFrame) -> pd.DataFrame:
    """Users, conversions, conversion rate and cost by number of touches."""
    return users.groupby("n_touches").agg(
        users=("user_id", "size"),
        conversions=("converted", "sum"),
        conversion_rate=("converted", "mean"),
        avg_journey_cost=("journey_cost", "mean"),
    )


def summarize_months(users: pd.DataFrame) -> pd.DataFrame:
    """Users, conversions and revenue by the month in which the journey started."""
    month = users["first_touch"].dt.to_period("M").rename("start_month")
    return users.groupby(month).agg(
        users=("user_id", "size"),
        conversions=("converted", "sum"),
        conversion_rate=("converted", "mean"),
        revenue=("revenue", "sum"),
    )


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save a figure to figures/ and close it."""
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT_DIR)}")


def plot_first_last_touch(positions: pd.DataFrame) -> None:
    """Grouped bars: how often each channel opens and closes a journey."""
    data = positions[["first_all", "last_all"]].rename(
        columns={"first_all": "First touch", "last_all": "Last touch"}
    )
    data = data.rename_axis("channel").reset_index()
    data = data.melt(id_vars="channel", var_name="position", value_name="share")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=data, x="channel", y="share", hue="position", ax=ax)
    ax.set_title("First and last touch by channel, all users (synthetic data)")
    ax.set_xlabel("Channel")
    ax.set_ylabel("Share of journeys")
    ax.legend(title="Position")
    save_figure(fig, "first_last_touch_share.png")


def plot_conversion_by_length(lengths: pd.DataFrame) -> None:
    """Bar chart of conversion rate by journey length, with group sizes."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=lengths.index, y=lengths["conversion_rate"], color="C0", ax=ax)
    labels = [f"n={n}" for n in lengths["users"]]
    ax.bar_label(ax.containers[0], labels=labels, padding=3)
    ax.margins(y=0.1)
    ax.set_title("Conversion rate by journey length (synthetic data)")
    ax.set_xlabel("Number of touchpoints")
    ax.set_ylabel("Conversion rate")
    save_figure(fig, "conversion_rate_by_journey_length.png")


def plot_time_to_conversion(users: pd.DataFrame) -> None:
    """Histogram of days from the first touch to conversion."""
    days = users.loc[users["converted"], "days_from_first_touch"]

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(x=days, binwidth=2, binrange=(0, days.max() + 2), ax=ax)
    ax.axvline(days.median(), color="black", linestyle="--", label=f"Median: {days.median():.1f} days")
    ax.set_title("Time from first touch to conversion (synthetic data)")
    ax.set_xlabel("Days")
    ax.set_ylabel("Converting users")
    ax.legend()
    save_figure(fig, "time_to_conversion.png")


def main() -> None:
    """Run the exploratory analysis."""
    touchpoints, conversions = load_data()
    users = build_user_journeys(touchpoints, conversions)

    print_overview("touchpoints", touchpoints)
    print_overview("conversions", conversions)
    print_quality_checks(touchpoints, conversions, users)
    print_statistics(touchpoints, conversions, users)

    positions = summarize_positions(users)
    lengths = summarize_journey_length(users)

    print_section("Channel summary (conv_rate_reached is not attribution)")
    print(summarize_channels(touchpoints, users).round(3).to_string())
    print_section("Share of journeys by first and last channel")
    print(positions.round(3).to_string())
    print_section("Journey length")
    print(lengths.round(3).to_string())
    print_section("Journeys by start month")
    print(summarize_months(users).round(3).to_string())

    print_section("Charts")
    FIGURES_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    plot_first_last_touch(positions)
    plot_conversion_by_length(lengths)
    plot_time_to_conversion(users)


if __name__ == "__main__":
    main()

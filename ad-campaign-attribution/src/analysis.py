"""Multi-model attribution analysis of the SYNTHETIC ad campaign data.

Compares first-touch, last-touch and linear attribution by channel, relates
attributed revenue to cost, prints the metrics, saves two charts to figures/
and a summary to reports/metrics.json.

The attribution models are fixed rules with nothing to fit, so there is no
train/test split. Sampling uncertainty is estimated with a user-level bootstrap.

Run from the project root (after python src/data_generator.py):
    python src/analysis.py
"""
import json

import matplotlib

matplotlib.use("Agg")  # draw to files only, no display needed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter, PercentFormatter

from data_generator import CHANNELS, PROJECT_DIR, SEED
from eda import FIGURES_DIR, load_data, print_section, save_figure
from utils import (
    MODELS,
    bootstrap_intervals,
    credit_matrices,
    prepare_conversion_paths,
    share_shifted,
    summarize_attribution,
)

REPORTS_DIR = PROJECT_DIR / "reports"
N_RESAMPLES = 2000
CONFIDENCE = 0.95
MODEL_LABELS = {"first_touch": "First touch", "last_touch": "Last touch", "linear": "Linear"}


def describe_paths(paths: pd.DataFrame) -> dict:
    """Describe the converting journeys, which decide how much models can differ."""
    journeys = paths.groupby("user_id").agg(
        touches=("channel", "size"), channels=("channel", "nunique"), revenue=("revenue", "first")
    )
    return {
        "conversions": int(len(journeys)),
        "revenue": float(journeys["revenue"].sum()),
        "single_touch_share": float((journeys["touches"] == 1).mean()),
        # Only journeys with 2+ channels can be credited differently by the models
        "multi_channel_share": float((journeys["channels"] > 1).mean()),
    }


def wide(summary: pd.DataFrame, column: str) -> pd.DataFrame:
    """Turn one metric into a channel-by-model table."""
    table = summary.pivot(index="channel", columns="model", values=column)
    return table.reindex(index=CHANNELS, columns=list(MODELS))


def compare_models(summary: pd.DataFrame) -> dict:
    """Share of revenue credit that moves between each pair of models."""
    shares = wide(summary, "revenue_share")
    pairs = [("first_touch", "last_touch"), ("first_touch", "linear"), ("last_touch", "linear")]
    return {f"{a}_vs_{b}": share_shifted(shares[a], shares[b]) for a, b in pairs}


def print_results(
    journeys: dict,
    summary: pd.DataFrame,
    intervals: pd.DataFrame,
    gaps: pd.DataFrame,
    shifts: dict,
) -> None:
    """Print the key metrics with labels."""
    print_section("Converting journeys (synthetic data)")
    print(f"Conversions: {journeys['conversions']}")
    print(f"Revenue: {journeys['revenue']:,.2f} USD")
    print(f"Single-touch journeys: {journeys['single_touch_share']:.1%}")
    print(f"Journeys with two or more channels: {journeys['multi_channel_share']:.1%}")

    titles = [
        ("conversions", "Attributed conversions", 1),
        ("revenue", "Attributed revenue (USD)", 2),
        ("revenue_share", "Share of attributed revenue", 3),
        ("roas", "Return on ad spend (revenue / cost; NaN = no cost)", 2),
        ("cost_per_conversion", "Cost per attributed conversion (USD; NaN = no cost)", 2),
    ]
    for column, title, digits in titles:
        print_section(title)
        print(wide(summary, column).round(digits).to_string())

    print_section("Channel cost, all users (USD)")
    cost = summary[summary["model"] == MODELS[0]].set_index("channel")["cost"]
    print(cost.round(2).to_string())

    print_section("Channel rank by attributed revenue (1 = most)")
    ranks = wide(summary, "revenue").rank(ascending=False, method="min")
    print(ranks.astype(int).to_string())

    print_section(f"{CONFIDENCE:.0%} bootstrap intervals ({N_RESAMPLES} resamples of users)")
    print(intervals.round(3).to_string(index=False))

    print_section("Revenue share: last touch minus first touch, with interval")
    print(gaps.round(3).to_string(index=False))

    print_section("Share of revenue credit that moves between channels")
    for pair, value in shifts.items():
        print(f"{pair:<30}{value:.1%}")


def plot_revenue_by_model(summary: pd.DataFrame) -> None:
    """Grouped bars of attributed revenue by channel and model."""
    data = summary.assign(model=summary["model"].map(MODEL_LABELS))

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=data, x="channel", y="revenue_share", hue="model", ax=ax)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_title("Share of attributed revenue by channel and model (synthetic data)")
    ax.set_xlabel("Channel")
    ax.set_ylabel("Share of revenue")
    ax.legend(title="Model")
    save_figure(fig, "attributed_revenue_share.png")


def plot_roas(summary: pd.DataFrame, intervals: pd.DataFrame) -> None:
    """Return on ad spend of channels with a cost, with bootstrap intervals."""
    data = summary.merge(intervals, on=["model", "channel"], validate="one_to_one")
    data = data[data["cost"] > 0]
    channels = [c for c in CHANNELS if c in set(data["channel"])]
    positions = np.arange(len(channels))

    fig, ax = plt.subplots(figsize=(10, 5))
    for offset, model in zip((-0.2, 0.0, 0.2), MODELS):
        rows = data[data["model"] == model].set_index("channel").reindex(channels)
        errors = np.vstack(
            [rows["roas"] - rows["roas_low"], rows["roas_high"] - rows["roas"]]
        ).clip(min=0)
        ax.errorbar(
            positions + offset,
            rows["roas"],
            yerr=errors,
            fmt="o",
            capsize=3,
            label=MODEL_LABELS[model],
        )

    # Log scale: cheap and expensive channels differ by a large factor
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.axhline(1, color="black", linestyle="--", linewidth=1, label="Revenue equals cost")
    ax.set_xticks(positions, channels)
    ax.set_title(
        f"Return on ad spend with {CONFIDENCE:.0%} bootstrap intervals (synthetic data)"
    )
    ax.set_xlabel("Channel (channels without cost are not shown)")
    ax.set_ylabel("Attributed revenue / cost (log scale)")
    ax.legend()
    save_figure(fig, "roas_by_model.png")


def to_records(table: pd.DataFrame) -> list[dict]:
    """Convert a table to JSON-ready records; NaN becomes null."""
    rounded = table.round(4).astype(object)
    return rounded.where(table.notna(), None).to_dict(orient="records")


def save_metrics(
    journeys: dict,
    summary: pd.DataFrame,
    intervals: pd.DataFrame,
    gaps: pd.DataFrame,
    shifts: dict,
) -> None:
    """Write the metrics summary to reports/metrics.json."""
    attribution = summary.merge(intervals, on=["model", "channel"], validate="one_to_one")
    metrics = {
        "data": "synthetic",
        "seed": SEED,
        "bootstrap": {"resamples": N_RESAMPLES, "confidence": CONFIDENCE, "unit": "user"},
        "converting_journeys": {key: round(value, 4) for key, value in journeys.items()},
        "attribution": to_records(attribution),
        "last_minus_first_revenue_share": to_records(gaps),
        "revenue_share_shifted_between_models": {k: round(v, 4) for k, v in shifts.items()},
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {path.relative_to(PROJECT_DIR)}")


def main() -> None:
    """Run the attribution analysis."""
    touchpoints, conversions = load_data()

    journeys = describe_paths(prepare_conversion_paths(touchpoints, conversions))
    matrices = credit_matrices(touchpoints, conversions, CHANNELS)
    summary = summarize_attribution(matrices, CHANNELS)
    intervals, gaps = bootstrap_intervals(
        matrices, CHANNELS, n_resamples=N_RESAMPLES, seed=SEED, level=CONFIDENCE
    )
    shifts = compare_models(summary)

    print_results(journeys, summary, intervals, gaps, shifts)

    print_section("Outputs")
    FIGURES_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    plot_revenue_by_model(summary)
    plot_roas(summary, intervals)
    save_metrics(journeys, summary, intervals, gaps, shifts)


if __name__ == "__main__":
    main()

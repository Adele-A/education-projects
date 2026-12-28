"""Generate SYNTHETIC marketing journey data for the attribution project.

Writes two tables to data/:
    touchpoints.csv  - one row per marketing interaction
    conversions.csv  - one row per converting user

Run from the project root:
    python src/data_generator.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"

SEED = 42
N_USERS = 1500
MAX_TOUCHES = 6
MAX_ROWS = 5000

START_DATE = pd.Timestamp("2025-01-01")
ENTRY_WINDOW_DAYS = 90  # journeys start within this many days of START_DATE

CHANNELS = ["paid_search", "social", "display", "email", "organic_search", "referral"]

# Channel mix (same order as CHANNELS) for the first and for later touches
FIRST_TOUCH_PROBS = [0.20, 0.28, 0.27, 0.03, 0.17, 0.05]
LATER_TOUCH_PROBS = [0.25, 0.15, 0.12, 0.25, 0.15, 0.08]

# Average cost of one touchpoint, in US dollars
BASE_COST = {
    "paid_search": 2.50,
    "social": 1.20,
    "display": 0.60,
    "email": 0.10,
    "organic_search": 0.00,
    "referral": 0.50,
}

# Conversion model: log-odds = BASE_LOG_ODDS + sum of lifts over all touches
BASE_LOG_ODDS = -2.4
CHANNEL_LIFT = {
    "paid_search": 0.45,
    "social": 0.15,
    "display": 0.10,
    "email": 0.40,
    "organic_search": 0.30,
    "referral": 0.35,
}


def generate_journey(rng: np.random.Generator) -> tuple[list[str], list[pd.Timestamp]]:
    """Return the channels and timestamps of one user's journey, in time order."""
    n_touches = min(1 + rng.poisson(1.6), MAX_TOUCHES)

    channels = [str(rng.choice(CHANNELS, p=FIRST_TOUCH_PROBS))]
    channels += [str(c) for c in rng.choice(CHANNELS, size=n_touches - 1, p=LATER_TOUCH_PROBS)]

    # Gaps between touches: about 3 days on average, limited to 1 hour - 14 days
    start = START_DATE + pd.Timedelta(seconds=int(rng.integers(0, ENTRY_WINDOW_DAYS * 86400)))
    gap_hours = np.clip(rng.exponential(72, size=n_touches - 1), 1, 14 * 24)
    offsets = np.concatenate([[0.0], np.cumsum(gap_hours)])
    times = [start + pd.Timedelta(seconds=int(h * 3600)) for h in offsets]

    return channels, times


def generate_data(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the touchpoints and conversions tables."""
    rng = np.random.default_rng(seed)
    touches = []
    conversions = []

    for user_id in range(1, N_USERS + 1):
        channels, times = generate_journey(rng)

        for channel, time in zip(channels, times):
            cost = BASE_COST[channel] * rng.uniform(0.8, 1.2)
            touches.append(
                {"user_id": user_id, "timestamp": time, "channel": channel, "cost": round(cost, 2)}
            )

        log_odds = BASE_LOG_ODDS + sum(CHANNEL_LIFT[c] for c in channels)
        if rng.random() < 1 / (1 + np.exp(-log_odds)):
            # Conversion happens 5 minutes to 7 days after the last touch
            delay = pd.Timedelta(seconds=int(rng.integers(300, 7 * 86400)))
            revenue = np.clip(rng.lognormal(mean=4.3, sigma=0.5), 20, 500)
            conversions.append(
                {
                    "user_id": user_id,
                    "conversion_timestamp": times[-1] + delay,
                    "revenue": round(float(revenue), 2),
                }
            )

    touchpoints = pd.DataFrame(touches).sort_values(["timestamp", "user_id"], ignore_index=True)
    touchpoints.insert(0, "touchpoint_id", np.arange(1, len(touchpoints) + 1))

    converted = pd.DataFrame(conversions).sort_values(
        ["conversion_timestamp", "user_id"], ignore_index=True
    )
    converted.insert(0, "conversion_id", np.arange(1, len(converted) + 1))

    return touchpoints, converted


def main() -> None:
    """Generate the data and save it as CSV files."""
    touchpoints, conversions = generate_data()

    for name, table in [("touchpoints", touchpoints), ("conversions", conversions)]:
        if len(table) > MAX_ROWS:
            raise ValueError(f"{name} has {len(table)} rows, above the limit of {MAX_ROWS}")

    os.makedirs(DATA_DIR, exist_ok=True)
    for name, table in [("touchpoints", touchpoints), ("conversions", conversions)]:
        path = DATA_DIR / f"{name}.csv"
        table.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S")
        print(f"Saved {len(table)} rows to {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()

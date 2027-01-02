"""Generate SYNTHETIC restaurant tip data for the analysis project.

Writes two CSV files to data/:
    servers.csv - one row per server
    visits.csv  - one row per paid table visit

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
N_SERVERS = 25
N_VISITS = 4000


def generate_servers(rng: np.random.Generator) -> pd.DataFrame:
    """Create the server table with years of experience.

    Args:
        rng: Seeded NumPy random generator used for all draws.

    Returns:
        DataFrame with one row per server and the columns server_id
        (1 to N_SERVERS) and experience_years (gamma draw clipped to
        0-15 years, rounded to 1 decimal).
    """
    experience = np.clip(rng.gamma(shape=2.0, scale=2.2, size=N_SERVERS), 0, 15)
    return pd.DataFrame(
        {
            "server_id": np.arange(1, N_SERVERS + 1),
            "experience_years": experience.round(1),
        }
    )


def generate_visits(rng: np.random.Generator, servers: pd.DataFrame) -> pd.DataFrame:
    """Create the visit table, including bill and tip amounts.

    The draws happen in a fixed order, so the output is reproducible for
    a given seed. The tip percentage is built from the built-in effects
    (payment, party size, bill, wait, experience, weekend, patio and a
    per-server effect) plus noise, and is then converted back to tip
    amounts and percentages.

    Args:
        rng: Seeded NumPy random generator used for all draws.
        servers: Server table from generate_servers. Its experience_years
            column feeds the expected tip percentage, and its server_id
            values are the only ones assigned to visits.

    Returns:
        DataFrame with one row per visit (N_VISITS rows), sorted by
        visit_date, with the columns described in data_description.md.
    """
    # Visit dates: Friday to Sunday are busier than other days
    calendar = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    day_weights = np.where(calendar.dayofweek >= 4, 1.6, 1.0)
    dates = pd.DatetimeIndex(
        rng.choice(calendar, size=N_VISITS, p=day_weights / day_weights.sum())
    ).sort_values()
    is_weekend = np.asarray(dates.dayofweek >= 5)

    server_id = rng.choice(servers["server_id"].to_numpy(), size=N_VISITS)
    meal_period = rng.choice(["Lunch", "Dinner"], size=N_VISITS, p=[0.38, 0.62])
    party_size = rng.choice(
        np.arange(1, 9),
        size=N_VISITS,
        p=[0.12, 0.38, 0.17, 0.18, 0.07, 0.05, 0.02, 0.01],
    )
    table_location = rng.choice(
        ["Indoor", "Patio", "Bar"], size=N_VISITS, p=[0.65, 0.23, 0.12]
    )
    payment_method = rng.choice(
        ["Card", "Cash", "Mobile"], size=N_VISITS, p=[0.62, 0.23, 0.15]
    )

    # Bill grows with party size; dinner costs more per guest than lunch
    median_spend = np.where(meal_period == "Dinner", 30.0, 18.0)
    spend_per_guest = median_spend * rng.lognormal(0.0, 0.28, size=N_VISITS)
    bill_amount = np.clip(party_size * spend_per_guest, 8, 600).round(2)

    # Waits are longer on weekends and for larger parties
    wait_minutes = (
        rng.gamma(shape=4.0, scale=3.2, size=N_VISITS)
        + 3.0 * is_weekend
        + 0.8 * party_size
    )
    wait_minutes = np.clip(wait_minutes.round(), 3, 60).astype(int)

    # Latent tip percentage: built-in effects plus server and visit noise
    experience = servers.set_index("server_id").loc[server_id, "experience_years"]
    server_effect = rng.normal(0.0, 0.9, size=len(servers))[server_id - 1]
    expected_pct = (
        17.5
        + 1.4 * (payment_method != "Cash")
        - 0.30 * (party_size - 1)
        - 1.0 * np.log(bill_amount / 50)
        - 0.09 * (wait_minutes - 15)
        + 0.15 * np.minimum(experience.to_numpy(), 10)
        + 0.35 * is_weekend
        + 0.30 * (table_location == "Patio")
        + server_effect
    )
    raw_pct = np.clip(expected_pct + rng.normal(0.0, 3.5, size=N_VISITS), 0, 40)
    raw_pct[rng.random(N_VISITS) < 0.025] = 0.0  # some guests leave no tip

    # Cash tips are usually rounded to the nearest half dollar
    raw_tip = bill_amount * raw_pct / 100
    tip_amount = np.where(
        payment_method == "Cash", np.round(raw_tip * 2) / 2, raw_tip
    ).round(2)

    return pd.DataFrame(
        {
            "visit_id": np.arange(1, N_VISITS + 1),
            "server_id": server_id,
            "visit_date": dates.strftime("%Y-%m-%d"),
            "day_of_week": dates.day_name(),
            "meal_period": meal_period,
            "party_size": party_size,
            "table_location": table_location,
            "payment_method": payment_method,
            "wait_minutes": wait_minutes,
            "bill_amount": bill_amount,
            "tip_amount": tip_amount,
            "tip_pct": (tip_amount / bill_amount * 100).round(2),
        }
    )


def main() -> None:
    """Generate both tables and save them as CSV files in data/.

    Creates the data/ folder if needed, then writes servers.csv and
    visits.csv and prints the number of rows saved for each.
    """
    rng = np.random.default_rng(SEED)
    servers = generate_servers(rng)
    visits = generate_visits(rng, servers)

    os.makedirs(DATA_DIR, exist_ok=True)
    for name, table in (("servers", servers), ("visits", visits)):
        path = DATA_DIR / f"{name}.csv"
        table.to_csv(path, index=False)
        print(f"Saved {len(table)} synthetic rows to {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()

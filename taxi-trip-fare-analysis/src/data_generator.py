"""Generate SYNTHETIC taxi data for the Taxi Trip Fare Analysis project.

Writes data/zones.csv and data/trips.csv. All zones and trips are fictional.
Run from the project root: python src/data_generator.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"

SEED = 42
N_TRIPS = 5000

# zone_id, zone_name, zone_type, x_km, y_km, popularity
ZONES = [
    (1, "Central Station", "downtown", 0.0, 0.0, 10.0),
    (2, "Old Town", "downtown", 1.2, 0.8, 8.0),
    (3, "Market Square", "downtown", -0.9, 1.1, 7.0),
    (4, "Finance District", "business", 1.8, -1.0, 8.0),
    (5, "Tech Park", "business", 6.5, 3.0, 5.0),
    (6, "Riverside", "entertainment", -2.0, -1.5, 6.0),
    (7, "Arena Quarter", "entertainment", 3.0, 3.5, 4.0),
    (8, "North Hills", "residential", 0.5, 7.5, 5.0),
    (9, "Lakeside", "residential", -6.0, 4.0, 4.0),
    (10, "West End", "residential", -7.5, -0.5, 4.0),
    (11, "South Gardens", "residential", 0.0, -6.5, 5.0),
    (12, "East Village", "residential", 5.5, -1.5, 5.0),
    (13, "Harbor Works", "industrial", -5.0, -6.0, 2.0),
    (14, "Freight Yards", "industrial", 8.0, -5.0, 1.5),
    (15, "City Airport", "airport", 16.0, 6.0, 5.0),
]

# Relative demand by hour (0-23)
WEEKDAY_HOURS = [2, 1, 1, 1, 1, 2, 4, 8, 10, 7, 5, 5,
                 6, 6, 5, 6, 8, 10, 10, 8, 6, 5, 4, 3]
WEEKEND_HOURS = [7, 6, 5, 4, 2, 1, 2, 2, 3, 4, 5, 6,
                 7, 7, 6, 6, 6, 7, 8, 8, 8, 8, 9, 8]

# Typical driving speed in km/h by hour (0-23)
SPEED_BY_HOUR = np.array([34, 35, 36, 36, 35, 33, 28, 21, 18, 21, 24, 24,
                          23, 23, 23, 22, 19, 17, 18, 22, 26, 28, 30, 32],
                         dtype=float)

# Monday to Sunday
WEEKDAY_WEIGHTS = np.array([0.90, 0.92, 0.95, 1.02, 1.20, 1.15, 0.86])


def make_zones():
    """Return the zone lookup table (without the internal popularity weight)."""
    columns = ["zone_id", "zone_name", "zone_type", "x_km", "y_km", "popularity"]
    return pd.DataFrame(ZONES, columns=columns).drop(columns="popularity")


def make_pickup_times(rng, n):
    """Draw sorted pickup timestamps in 2025 with weekly and daily patterns."""
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    day_weights = WEEKDAY_WEIGHTS[dates.dayofweek]
    days = dates[rng.choice(len(dates), size=n, p=day_weights / day_weights.sum())]

    weekend = days.dayofweek >= 5
    hours = np.zeros(n, dtype=int)
    for mask, weights in ((~weekend, WEEKDAY_HOURS), (weekend, WEEKEND_HOURS)):
        probs = np.array(weights, dtype=float)
        hours[mask] = rng.choice(24, size=mask.sum(), p=probs / probs.sum())

    seconds = hours * 3600 + rng.integers(0, 3600, size=n)
    return (days + pd.to_timedelta(seconds, unit="s")).sort_values()


def zone_probabilities(hour, is_weekend, is_pickup):
    """Zone choice probabilities, shifted by commuting and nightlife patterns."""
    weights = np.array([zone[5] for zone in ZONES])
    types = np.array([zone[2] for zone in ZONES])

    if not is_weekend and 6 <= hour <= 9:
        # Morning commute: from residential zones to work
        boosted = ["residential"] if is_pickup else ["business", "downtown"]
        weights[np.isin(types, boosted)] *= 2.5
    elif not is_weekend and 16 <= hour <= 19:
        # Evening commute: from work back home
        boosted = ["business", "downtown"] if is_pickup else ["residential"]
        weights[np.isin(types, boosted)] *= 2.5
    elif hour >= 21 or hour <= 2:
        boosted = "entertainment" if is_pickup else "residential"
        weights[types == boosted] *= 2.5

    return weights / weights.sum()


def make_trips(rng, zones, n=N_TRIPS):
    """Build the trip table: route, distance, duration, fare and payment."""
    pickup = make_pickup_times(rng, n)
    hour = pickup.hour.to_numpy()
    weekend = pickup.dayofweek.to_numpy() >= 5

    # Rain is decided per calendar day, so trips on one day share the weather
    rainy_days = rng.random(365) < 0.25
    is_rainy = rainy_days[pickup.dayofyear.to_numpy() - 1]

    zone_ids = zones["zone_id"].to_numpy()
    pu_zone = np.array([
        rng.choice(zone_ids, p=zone_probabilities(h, w, True))
        for h, w in zip(hour, weekend)
    ])
    do_zone = np.array([
        rng.choice(zone_ids, p=zone_probabilities(h, w, False))
        for h, w in zip(hour, weekend)
    ])

    # Distance: straight line between zone centers times a road detour factor
    coords = zones.set_index("zone_id")[["x_km", "y_km"]]
    delta = coords.loc[do_zone].to_numpy() - coords.loc[pu_zone].to_numpy()
    straight = np.hypot(delta[:, 0], delta[:, 1])
    road = straight * rng.normal(1.3, 0.1, size=n).clip(1.05, 1.6)
    # Trips inside one zone are short; others vary with the exact address
    local = rng.lognormal(mean=np.log(1.4), sigma=0.45, size=n)
    distance = np.where(pu_zone == do_zone, local, road + rng.normal(0, 0.5, size=n))
    distance = np.round(np.clip(distance, 0.3, 60.0), 2)

    zone_type = zones.set_index("zone_id")["zone_type"]
    pu_type = zone_type.loc[pu_zone].to_numpy()
    do_type = zone_type.loc[do_zone].to_numpy()
    airport = (pu_type == "airport") | (do_type == "airport")
    downtown = (pu_type == "downtown") | (do_type == "downtown")

    # Duration: depends on time of day, weekend, weather and route type
    speed = SPEED_BY_HOUR[hour].copy()
    speed[weekend] = speed[weekend] * 0.4 + 28 * 0.6  # weaker rush hour
    speed[downtown] *= 0.85
    speed[airport] *= 1.35  # mostly highway
    speed[is_rainy] *= 0.87
    speed *= rng.lognormal(mean=0.0, sigma=0.15, size=n)
    duration = 1.5 + distance / speed * 60
    duration = np.round(np.clip(duration, 2.0, 180.0), 1)

    # Fare: base + distance + time + surcharges + noise
    night = (hour >= 20) | (hour < 6)
    rush = ~weekend & (hour >= 16) & (hour <= 19)
    fare = (3.0 + 1.6 * distance + 0.35 * duration
            + 1.0 * night + 1.5 * rush + 5.0 * airport
            + rng.normal(0, 0.8, size=n))
    fare = np.round(np.clip(fare, 5.0, 200.0), 2)

    # Tips are recorded only for card and app payments
    payment = rng.choice(["card", "app", "cash"], size=n, p=[0.50, 0.30, 0.20])
    tips_given = (payment != "cash") & (rng.random(n) < 0.75)
    tip = fare * rng.normal(0.15, 0.05, size=n).clip(0.02, 0.35) * tips_given
    tip = np.round(np.clip(tip, 0.0, 70.0), 2)

    return pd.DataFrame({
        "trip_id": np.arange(1, n + 1),
        "pickup_datetime": pickup,
        "pickup_zone_id": pu_zone,
        "dropoff_zone_id": do_zone,
        "passenger_count": rng.choice([1, 2, 3, 4], size=n,
                                      p=[0.70, 0.18, 0.07, 0.05]),
        "is_rainy": is_rainy.astype(int),
        "trip_distance_km": distance,
        "duration_min": duration,
        "fare_amount": fare,
        "payment_type": payment,
        "tip_amount": tip,
    })


def main():
    """Generate both tables and save them as CSV files."""
    rng = np.random.default_rng(SEED)
    zones = make_zones()
    trips = make_trips(rng, zones)

    os.makedirs(DATA_DIR, exist_ok=True)
    for name, table in (("zones", zones), ("trips", trips)):
        path = DATA_DIR / f"{name}.csv"
        table.to_csv(path, index=False)
        print(f"Saved {len(table)} rows to {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()

"""Generate a SYNTHETIC hourly bike-sharing dataset.

The data is produced entirely by this script (numpy, fixed seed 42) and does
not represent any real system. Output: data/bike_rentals.csv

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
START_DATE = "2023-04-01"
N_DAYS = 200  # 200 * 24 = 4800 rows (limit is 5000 per table)

# Fictional-calendar public holidays that fall inside the generated period
HOLIDAYS = pd.to_datetime(
    ["2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04", "2023-10-09"]
).date

WEATHER_STATES = ["clear", "cloudy", "light_rain", "heavy_rain"]
# Day-to-day Markov transition matrix (rows: today, columns: tomorrow)
WEATHER_TRANSITIONS = np.array([
    [0.70, 0.20, 0.08, 0.02],
    [0.30, 0.40, 0.24, 0.06],
    [0.20, 0.35, 0.35, 0.10],
    [0.15, 0.30, 0.35, 0.20],
])
# Multiplicative effect of weather on demand
WEATHER_DEMAND_FACTOR = np.array([1.00, 0.85, 0.45, 0.15])
# Typical relative humidity (%) by weather state
WEATHER_HUMIDITY = np.array([50.0, 62.0, 78.0, 90.0])


def gauss(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Unnormalised Gaussian bump used to build hourly demand profiles.

    Args:
        x: Input values (e.g. hour of day or feels-like temperature).
        mu: Centre of the bump.
        sigma: Width of the bump.

    Returns:
        Array with the same shape as ``x``, values in (0, 1].
    """
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def season_from_month(month: int) -> str:
    """Return the meteorological season (northern hemisphere) for a month.

    Args:
        month: Calendar month, 1 to 12.

    Returns:
        One of ``spring``, ``summer``, ``autumn`` or ``winter``.
    """
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    return "winter"


def simulate_weather(
    rng: np.random.Generator, timestamps: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate hourly weather category, temperature, humidity, wind, feels-like.

    Args:
        rng: Seeded random generator used for all draws.
        timestamps: Consecutive hourly timestamps, length a multiple of 24.

    Returns:
        Tuple ``(hourly_state, temp, feels, humidity, wind)`` of arrays with
        one value per hour. ``hourly_state`` holds integer indices into
        ``WEATHER_STATES``.
    """
    n_hours = len(timestamps)
    n_days = n_hours // 24
    hour = timestamps.hour.to_numpy()
    day_idx = np.repeat(np.arange(n_days), 24)
    doy = timestamps.dayofyear.to_numpy()

    # --- Daily weather state via a Markov chain
    states = np.zeros(n_days, dtype=int)
    for d in range(1, n_days):
        states[d] = rng.choice(4, p=WEATHER_TRANSITIONS[states[d - 1]])
    hourly_state = states[day_idx]
    # Occasional hourly shift to a neighbouring state (weather changes within a day)
    shift = rng.choice([-1, 0, 1], size=n_hours, p=[0.05, 0.90, 0.05])
    hourly_state = np.clip(hourly_state + shift, 0, 3)

    # --- Temperature: seasonal cycle + autocorrelated daily anomaly + diurnal cycle
    seasonal = 15.0 + 10.0 * np.sin(2 * np.pi * (doy - 110) / 365.0)
    anomaly = np.zeros(n_days)
    for d in range(1, n_days):
        anomaly[d] = 0.7 * anomaly[d - 1] + rng.normal(0, 2.0)
    diurnal = 4.0 * np.sin(2 * np.pi * (hour - 9) / 24.0)  # peak around 15:00
    rain_cooling = np.where(hourly_state >= 2, -1.5, 0.0)
    temp = seasonal + anomaly[day_idx] + diurnal + rain_cooling
    temp = temp + rng.normal(0, 0.7, n_hours)
    temp = np.clip(temp, -5, 38)

    # --- Humidity: depends on weather, lower in the afternoon
    humidity = (WEATHER_HUMIDITY[hourly_state]
                - 10.0 * np.sin(2 * np.pi * (hour - 9) / 24.0)
                + rng.normal(0, 5.0, n_hours))
    humidity = np.clip(humidity, 20, 100)

    # --- Wind speed (km/h): gamma distributed, stronger in heavy rain
    wind = rng.gamma(shape=2.0, scale=7.0, size=n_hours)
    wind = wind * np.where(hourly_state == 3, 1.5, 1.0)
    wind = np.clip(wind, 0, 60)

    # --- Feels-like temperature: wind chill and a humid-heat adjustment
    feels = temp - 0.25 * np.maximum(wind - 5.0, 0.0)
    feels = feels + np.where(temp > 25, 0.05 * (humidity - 40.0), 0.0)
    feels = np.clip(feels, -15, 45)

    return hourly_state, temp, feels, humidity, wind


def simulate_demand(
    rng: np.random.Generator,
    timestamps: pd.DatetimeIndex,
    state: np.ndarray,
    feels: np.ndarray,
    wind: np.ndarray,
    working_day: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate casual and registered hourly rental counts.

    Args:
        rng: Seeded random generator used for all draws.
        timestamps: Consecutive hourly timestamps, length a multiple of 24.
        state: Hourly weather state indices (see ``simulate_weather``).
        feels: Hourly feels-like temperature in degrees Celsius.
        wind: Hourly wind speed in km/h.
        working_day: Boolean array, True for working days.

    Returns:
        Tuple ``(casual, registered)`` of integer count arrays, one value per hour.
    """
    n_hours = len(timestamps)
    hour = timestamps.hour.to_numpy().astype(float)
    day_idx = np.repeat(np.arange(n_hours // 24), 24)

    # Hourly profiles: commuter peaks on working days, leisure hump otherwise
    reg_work = (0.15 + 1.0 * gauss(hour, 8.0, 1.3) + 1.1 * gauss(hour, 17.5, 1.6)
                + 0.35 * gauss(hour, 12.5, 3.0))
    reg_off = 0.10 + 0.7 * gauss(hour, 14.0, 3.5)
    cas_work = 0.05 + 0.4 * gauss(hour, 15.0, 3.5)
    cas_off = 0.10 + 1.0 * gauss(hour, 14.0, 3.5)
    reg_profile = np.where(working_day, reg_work, reg_off)
    cas_profile = np.where(working_day, cas_work, cas_off)

    # Environmental effects: bell-shaped temperature, weather, wind
    temp_factor = 0.2 + 0.8 * gauss(feels, 23.0, 10.0)
    weather_factor = WEATHER_DEMAND_FACTOR[state]
    wind_factor = np.clip(1.0 - 0.01 * wind, 0.5, 1.0)
    # Mild upward trend over the period (system growth)
    growth = 1.0 + 0.15 * day_idx / (n_hours // 24)

    env = temp_factor * weather_factor * wind_factor * growth
    mu_registered = 120.0 * reg_profile * env
    mu_casual = 50.0 * cas_profile * env * temp_factor  # casual users are more weather sensitive

    def overdispersed_counts(mu: np.ndarray, r: float = 8.0) -> np.ndarray:
        """Negative binomial draw with mean mu and dispersion r.

        Args:
            mu: Expected counts per hour.
            r: Dispersion parameter; smaller values mean more overdispersion.

        Returns:
            Integer array of simulated counts.
        """
        mu = np.maximum(mu, 1e-6)
        return rng.negative_binomial(r, r / (r + mu))

    return overdispersed_counts(mu_casual), overdispersed_counts(mu_registered)


def generate_bike_rentals() -> pd.DataFrame:
    """Build the full hourly rentals table.

    Returns:
        DataFrame with one row per hour and the 17 columns listed in
        ``data_description.md``.
    """
    rng = np.random.default_rng(SEED)
    timestamps = pd.date_range(START_DATE, periods=N_DAYS * 24, freq="h")

    dates = timestamps.date
    is_holiday = np.isin(dates, HOLIDAYS)
    is_weekend = timestamps.dayofweek.to_numpy() >= 5
    working_day = ~(is_weekend | is_holiday)

    state, temp, feels, humidity, wind = simulate_weather(rng, timestamps)
    casual, registered = simulate_demand(rng, timestamps, state, feels, wind, working_day)

    df = pd.DataFrame({
        "record_id": np.arange(1, len(timestamps) + 1),
        "datetime": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
        "season": [season_from_month(m) for m in timestamps.month],
        "month": timestamps.month,
        "hour": timestamps.hour,
        "weekday": timestamps.day_name(),
        "is_weekend": is_weekend.astype(int),
        "is_holiday": is_holiday.astype(int),
        "working_day": working_day.astype(int),
        "weather": np.array(WEATHER_STATES)[state],
        "temperature_c": temp.round(1),
        "feels_like_c": feels.round(1),
        "humidity_pct": humidity.round(0).astype(int),
        "wind_speed_kmh": wind.round(1),
        "casual": casual,
        "registered": registered,
    })
    df["total_rentals"] = df["casual"] + df["registered"]
    return df


def main() -> None:
    """Generate the synthetic dataset and save it to data/bike_rentals.csv."""
    os.makedirs(DATA_DIR, exist_ok=True)
    df = generate_bike_rentals()
    assert len(df) <= 5000, "Table exceeds the 5000-row limit"
    out_path = DATA_DIR / "bike_rentals.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows x {df.shape[1]} columns to {out_path}")
    print(df.head())


if __name__ == "__main__":
    main()

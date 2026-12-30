"""Reusable attribution logic: journey preparation, credit rules and metrics.

The functions work on plain DataFrames with the columns described in
data_description.md and do not read or write files, so they can be tested.

Attribution rules (one conversion and its revenue are split over the touches
that happened up to the conversion):
    first_touch - all credit to the first touch
    last_touch  - all credit to the last touch
    linear      - equal credit to every touch
"""
import numpy as np
import pandas as pd

MODELS = ("first_touch", "last_touch", "linear")


def prepare_conversion_paths(
    touchpoints: pd.DataFrame, conversions: pd.DataFrame
) -> pd.DataFrame:
    """Return the touches that lead to each conversion, in time order.

    Touches of non-converting users and touches after the conversion are left out.
    Raises ValueError if a conversion has no touch to receive its credit.
    """
    paths = touchpoints.merge(
        conversions[["user_id", "conversion_timestamp", "revenue"]],
        on="user_id",
        how="inner",
        validate="many_to_one",
    )
    paths = paths[paths["timestamp"] <= paths["conversion_timestamp"]]

    orphaned = set(conversions["user_id"]) - set(paths["user_id"])
    if orphaned:
        raise ValueError(f"{len(orphaned)} conversions have no earlier touchpoint")

    return paths.sort_values(["user_id", "timestamp", "touchpoint_id"], ignore_index=True)


def add_attribution_weights(paths: pd.DataFrame) -> pd.DataFrame:
    """Add one weight column per model. Weights sum to 1 for every conversion.

    `paths` must be sorted in time order within each user.
    """
    weighted = paths.copy()
    by_user = weighted.groupby("user_id")
    position = by_user.cumcount()
    length = by_user["user_id"].transform("size")

    weighted["first_touch"] = (position == 0).astype(float)
    weighted["last_touch"] = (position == length - 1).astype(float)
    weighted["linear"] = 1.0 / length
    return weighted


def user_channel_matrix(
    table: pd.DataFrame, column: str, user_ids: np.ndarray, channels: list[str]
) -> np.ndarray:
    """Sum `column` into a matrix with one row per user and one column per channel."""
    totals = table.groupby(["user_id", "channel"])[column].sum().unstack(fill_value=0.0)
    return totals.reindex(index=user_ids, columns=channels, fill_value=0.0).to_numpy(dtype=float)


def credit_matrices(
    touchpoints: pd.DataFrame, conversions: pd.DataFrame, channels: list[str]
) -> dict:
    """Build user-by-channel matrices of cost, credited conversions and revenue.

    Keys are "cost", ("conversions", model) and ("revenue", model). Both the
    point estimates and the bootstrap are computed from these matrices.
    """
    unknown = set(touchpoints["channel"]) - set(channels)
    if unknown:
        raise ValueError(f"Unknown channel names: {sorted(unknown)}")

    user_ids = np.sort(touchpoints["user_id"].unique())
    weighted = add_attribution_weights(prepare_conversion_paths(touchpoints, conversions))

    # Cost includes every touch, also those of users who never converted
    matrices = {"cost": user_channel_matrix(touchpoints, "cost", user_ids, channels)}
    for model in MODELS:
        credit = weighted.assign(credited_revenue=weighted[model] * weighted["revenue"])
        matrices["conversions", model] = user_channel_matrix(credit, model, user_ids, channels)
        matrices["revenue", model] = user_channel_matrix(
            credit, "credited_revenue", user_ids, channels
        )
    return matrices


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise division that gives NaN where the denominator is not positive."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    result = np.full(np.broadcast(numerator, denominator).shape, np.nan)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return result


def summarize_attribution(matrices: dict, channels: list[str]) -> pd.DataFrame:
    """Return one row per model and channel with credit, shares and efficiency.

    roas is attributed revenue divided by channel cost. roas and
    cost_per_conversion are NaN when they are undefined (for example no cost).
    """
    cost = matrices["cost"].sum(axis=0)
    tables = []
    for model in MODELS:
        conversions = matrices["conversions", model].sum(axis=0)
        revenue = matrices["revenue", model].sum(axis=0)
        paid_conversions = np.where(cost > 0, conversions, 0.0)
        tables.append(
            pd.DataFrame(
                {
                    "model": model,
                    "channel": channels,
                    "cost": cost,
                    "conversions": conversions,
                    "conversion_share": safe_divide(conversions, conversions.sum()),
                    "revenue": revenue,
                    "revenue_share": safe_divide(revenue, revenue.sum()),
                    "roas": safe_divide(revenue, cost),
                    "cost_per_conversion": safe_divide(
                        np.where(cost > 0, cost, np.nan), paid_conversions
                    ),
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def bootstrap_intervals(
    matrices: dict,
    channels: list[str],
    n_resamples: int = 2000,
    seed: int = 42,
    level: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Percentile bootstrap intervals, resampling whole users with replacement.

    Returns two tables:
        intervals - revenue share and ROAS limits per model and channel
        gaps      - last-touch minus first-touch revenue share per channel
    All models use the same resamples, so the gaps are paired comparisons.
    """
    rng = np.random.default_rng(seed)
    n_users = matrices["cost"].shape[0]
    shape = (n_resamples, len(MODELS), len(channels))
    shares = np.empty(shape)
    roas = np.empty(shape)

    for i in range(n_resamples):
        # How many times each user appears in this resample
        counts = np.bincount(rng.integers(0, n_users, size=n_users), minlength=n_users)
        cost = counts @ matrices["cost"]
        for j, model in enumerate(MODELS):
            revenue = counts @ matrices["revenue", model]
            shares[i, j] = safe_divide(revenue, revenue.sum())
            roas[i, j] = safe_divide(revenue, cost)

    tail = 100 * (1 - level) / 2
    limits = [tail, 100 - tail]
    share_low, share_high = np.percentile(shares, limits, axis=0)
    roas_low, roas_high = np.percentile(roas, limits, axis=0)
    intervals = pd.concat(
        [
            pd.DataFrame(
                {
                    "model": model,
                    "channel": channels,
                    "revenue_share_low": share_low[j],
                    "revenue_share_high": share_high[j],
                    "roas_low": roas_low[j],
                    "roas_high": roas_high[j],
                }
            )
            for j, model in enumerate(MODELS)
        ],
        ignore_index=True,
    )

    first, last = MODELS.index("first_touch"), MODELS.index("last_touch")
    gap_low, gap_high = np.percentile(shares[:, last] - shares[:, first], limits, axis=0)
    point = {
        model: matrices["revenue", model].sum(axis=0)
        for model in ("first_touch", "last_touch")
    }
    gaps = pd.DataFrame(
        {
            "channel": channels,
            "last_minus_first": safe_divide(point["last_touch"], point["last_touch"].sum())
            - safe_divide(point["first_touch"], point["first_touch"].sum()),
            "low": gap_low,
            "high": gap_high,
        }
    )
    return intervals, gaps


def share_shifted(shares_a: pd.Series, shares_b: pd.Series) -> float:
    """Fraction of total credit that moves between channels from one model to another.

    0 means both models give identical shares, 1 means no overlap at all.
    """
    return float(0.5 * (shares_a - shares_b).abs().sum())

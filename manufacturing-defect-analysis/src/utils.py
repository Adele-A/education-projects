"""Reusable helpers for the SYNTHETIC manufacturing defect analysis.

Contains:
- SPC helpers (p-chart, individuals chart, run rule, signal summary);
- root-cause helpers (Pareto table, chi-square test of defect rates across groups);
- model helpers (feature preparation, weighted evaluation, binomial GLM, odds ratios).

Nothing here reads or writes files except load_tables, so the functions are easy to test.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency
from sklearn.metrics import log_loss, roc_auc_score

# Number of initial days used as the in-control reference period (Phase I)
BASELINE_DAYS = 100

# d2 constant for moving ranges of size 2 (individuals chart sigma estimate)
D2_MR2 = 1.128

CATEGORICAL_FEATURES = ["machine_id", "shift", "supplier", "operator_id", "product_type"]

# Nominal process values used to centre the numeric features
NOMINAL_TEMPERATURE_C = 200.0
NOMINAL_PRESSURE_BAR = 5.0
NOMINAL_DIAMETER_MM = 25.0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_tables(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both CSV tables; raise FileNotFoundError if they are missing."""
    batches_path = Path(data_dir) / "production_batches.csv"
    defects_path = Path(data_dir) / "defects.csv"
    if not batches_path.exists() or not defects_path.exists():
        raise FileNotFoundError("Data files not found. Run: python src/data_generator.py")
    batches = pd.read_csv(batches_path, parse_dates=["production_date"])
    defects = pd.read_csv(defects_path)
    return batches, defects


# ---------------------------------------------------------------------------
# SPC helpers
# ---------------------------------------------------------------------------
def daily_subgroups(batches: pd.DataFrame) -> pd.DataFrame:
    """Pool batches into one subgroup per production day (defects, units, rate)."""
    daily = (
        batches.groupby("production_date")
        .agg(defects=("defects_count", "sum"), units=("units_inspected", "sum"))
        .reset_index()
        .rename(columns={"production_date": "date"})
    )
    daily["rate"] = daily["defects"] / daily["units"]
    return daily


def p_chart_limits(units: np.ndarray, p_bar: float, sigma: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Three-sigma p-chart limits for variable subgroup sizes, clipped to [0, 1]."""
    units = np.asarray(units, dtype=float)
    se = np.sqrt(p_bar * (1.0 - p_bar) / units)
    lcl = np.maximum(p_bar - sigma * se, 0.0)
    ucl = np.minimum(p_bar + sigma * se, 1.0)
    return lcl, ucl


def run_rule_signals(values: np.ndarray, center: float, run_length: int = 8) -> np.ndarray:
    """Flag points that belong to a run of `run_length` or more on one side of the centre line.

    A point is flagged once the current run on the same side has reached
    `run_length` points (the flag stays on while the run continues).
    Points exactly on the centre line break a run.
    """
    values = np.asarray(values, dtype=float)
    flags = np.zeros(len(values), dtype=bool)
    side = np.sign(values - center)
    run = 0
    previous = 0.0
    for i, s in enumerate(side):
        if s != 0 and s == previous:
            run += 1
        elif s != 0:
            run = 1
        else:
            run = 0
        previous = s
        if run >= run_length:
            flags[i] = True
    return flags


def p_chart_frame(daily: pd.DataFrame, baseline_n: int) -> tuple[pd.DataFrame, float]:
    """Build a p-chart table; the centre line comes from the first `baseline_n` subgroups."""
    if baseline_n < 1 or baseline_n > len(daily):
        raise ValueError("baseline_n must be between 1 and the number of subgroups")
    base = daily.iloc[:baseline_n]
    p_bar = float(base["defects"].sum() / base["units"].sum())
    lcl, ucl = p_chart_limits(daily["units"].to_numpy(), p_bar)

    chart = pd.DataFrame(
        {
            "date": daily["date"].to_numpy(),
            "value": daily["rate"].to_numpy(),
            "center": p_bar,
            "lcl": lcl,
            "ucl": ucl,
        }
    )
    chart["beyond_limits"] = (chart["value"] > chart["ucl"]) | (chart["value"] < chart["lcl"])
    chart["run_signal"] = run_rule_signals(chart["value"].to_numpy(), p_bar)
    chart["signal"] = chart["beyond_limits"] | chart["run_signal"]
    return chart, p_bar


def individuals_chart(dates: pd.Series, values: pd.Series, baseline_n: int, sigma: float = 3.0) -> pd.DataFrame:
    """Individuals (X) chart on batch-level values.

    The centre line is the mean of the first `baseline_n` values and sigma is
    estimated from the average moving range of that baseline (MR-bar / 1.128).
    """
    values = pd.Series(np.asarray(values, dtype=float))
    if baseline_n < 2 or baseline_n > len(values):
        raise ValueError("baseline_n must be between 2 and the number of points")
    base = values.iloc[:baseline_n]
    center = float(base.mean())
    sigma_hat = float(base.diff().abs().dropna().mean() / D2_MR2)

    chart = pd.DataFrame(
        {
            "date": pd.to_datetime(np.asarray(dates)),
            "value": values.to_numpy(),
            "center": center,
            "lcl": center - sigma * sigma_hat,
            "ucl": center + sigma * sigma_hat,
            "sigma_hat": sigma_hat,
        }
    )
    chart["beyond_limits"] = (chart["value"] > chart["ucl"]) | (chart["value"] < chart["lcl"])
    chart["run_signal"] = run_rule_signals(chart["value"].to_numpy(), center)
    chart["signal"] = chart["beyond_limits"] | chart["run_signal"]
    return chart


def summarize_signals(chart: pd.DataFrame, baseline_n: int) -> dict:
    """Count signals in the baseline and monitoring phases and find the first monitoring signal."""
    signal = chart["signal"].to_numpy()
    monitoring_positions = np.flatnonzero(signal[baseline_n:])
    first_date = None
    if len(monitoring_positions) > 0:
        first_date = str(pd.Timestamp(chart["date"].iloc[baseline_n + monitoring_positions[0]]).date())
    return {
        "n_points": int(len(chart)),
        "baseline_points": int(baseline_n),
        "baseline_signals": int(signal[:baseline_n].sum()),
        "monitoring_points": int(len(chart) - baseline_n),
        "monitoring_signals": int(signal[baseline_n:].sum()),
        "monitoring_beyond_limits": int(chart["beyond_limits"].to_numpy()[baseline_n:].sum()),
        "monitoring_run_rule": int(chart["run_signal"].to_numpy()[baseline_n:].sum()),
        "first_monitoring_signal_date": first_date,
    }


# ---------------------------------------------------------------------------
# Root-cause helpers
# ---------------------------------------------------------------------------
def pareto_table(defects: pd.DataFrame, value_col: str | None = None) -> pd.DataFrame:
    """Pareto table of defect types by count (value_col=None) or by the sum of a column."""
    if value_col is None:
        totals = defects.groupby("defect_type").size().astype(float)
    else:
        totals = defects.groupby("defect_type")[value_col].sum()
    table = totals.sort_values(ascending=False).to_frame("value")
    table["share"] = table["value"] / table["value"].sum()
    table["cumulative_share"] = table["share"].cumsum()
    return table


def group_rate_test(batches: pd.DataFrame, col: str) -> dict:
    """Chi-square test that the defect rate is equal across the levels of `col`.

    Units are treated as independent Bernoulli trials; the test is marginal
    (it does not adjust for other factors).
    """
    table = batches.groupby(col).agg(
        defects=("defects_count", "sum"), units=("units_inspected", "sum")
    )
    contingency = np.column_stack(
        [table["defects"].to_numpy(), (table["units"] - table["defects"]).to_numpy()]
    )
    chi2, p_value, dof, _ = chi2_contingency(contingency)
    return {
        "factor": col,
        "levels": int(len(table)),
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_value),
    }


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
def prepare_features(batches: pd.DataFrame) -> pd.DataFrame:
    """Build the numeric design matrix for the defect-probability model.

    Numeric process settings are centred on their nominal values and scaled
    to interpretable units; categorical factors are one-hot encoded with the
    first level (alphabetical) as the reference.
    """
    numeric = pd.DataFrame(
        {
            "temp_excess_c": batches["temperature_c"] - NOMINAL_TEMPERATURE_C,
            "pressure_dev_0p1bar": (batches["pressure_bar"] - NOMINAL_PRESSURE_BAR) / 0.1,
            "diameter_dev_0p01mm": (batches["avg_diameter_mm"] - NOMINAL_DIAMETER_MM) / 0.01,
        }
    )
    categorical = pd.get_dummies(batches[CATEGORICAL_FEATURES], drop_first=True, dtype=float)
    features = pd.concat([numeric, categorical], axis=1).astype(float)
    return features.reset_index(drop=True)


def expand_to_weighted_rows(
    features: pd.DataFrame, defects: np.ndarray, units: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Turn batch-level counts into two weighted rows per batch.

    One row (y=1) weighted by the number of defective units and one row (y=0)
    weighted by the number of good units. Rows with zero weight are dropped.
    This is equivalent to a unit-level logistic regression.
    """
    defects = np.asarray(defects, dtype=float)
    units = np.asarray(units, dtype=float)
    stacked = pd.concat([features, features], ignore_index=True)
    y = np.r_[np.ones(len(features)), np.zeros(len(features))]
    weights = np.r_[defects, units - defects]
    keep = weights > 0
    return stacked.loc[keep].reset_index(drop=True), y[keep], weights[keep]


def evaluate_model(model, features: pd.DataFrame, defects: np.ndarray, units: np.ndarray,
                   baseline_rate: float) -> dict:
    """Unit-weighted ROC AUC and log loss, plus observed vs expected defect totals."""
    defects = np.asarray(defects, dtype=float)
    units = np.asarray(units, dtype=float)
    stacked, y, weights = expand_to_weighted_rows(features, defects, units)
    p_unit = model.predict_proba(stacked)[:, 1]
    p_batch = model.predict_proba(features)[:, 1]

    baseline_p = np.full(len(y), baseline_rate)
    return {
        "roc_auc": float(roc_auc_score(y, p_unit, sample_weight=weights)),
        "log_loss": float(log_loss(y, p_unit, sample_weight=weights, labels=[0, 1])),
        "baseline_log_loss": float(log_loss(y, baseline_p, sample_weight=weights, labels=[0, 1])),
        "observed_defects": int(defects.sum()),
        "expected_defects": float((p_batch * units).sum()),
    }


def fit_binomial_glm(features: pd.DataFrame, defects: np.ndarray, units: np.ndarray):
    """Fit a binomial GLM (logit link) on batch-level counts with statsmodels."""
    defects = np.asarray(defects, dtype=float)
    units = np.asarray(units, dtype=float)
    exog = sm.add_constant(features, has_constant="add")
    endog = np.column_stack([defects, units - defects])
    return sm.GLM(endog, exog, family=sm.families.Binomial()).fit()


def odds_ratio_table(result) -> pd.DataFrame:
    """Odds ratios, 95% confidence intervals and p-values from a fitted GLM (no intercept)."""
    ci = result.conf_int()
    table = pd.DataFrame(
        {
            "odds_ratio": np.exp(result.params),
            "ci_low": np.exp(ci[0]),
            "ci_high": np.exp(ci[1]),
            "p_value": result.pvalues,
        }
    )
    return table.drop(index="const")


def dispersion_ratio(result) -> float:
    """Pearson chi-square / residual df; values well above 1 suggest overdispersion."""
    return float(result.pearson_chi2 / result.df_resid)

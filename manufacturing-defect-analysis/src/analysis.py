"""Main analysis for the SYNTHETIC manufacturing defect project.

Run from the project root:
    python src/analysis.py

Steps:
1. SPC: daily p-chart of the defect rate, individuals charts for the diameter of
   machine M07 and the temperature of machine M05 (limits from a baseline period).
2. Root cause: Pareto analysis of defect types, chi-square tests of defect rate
   across groups.
3. Model: logistic regression of unit-level defect probability on the candidate
   factors (train/test split by batch, random_state=42) plus a binomial GLM
   on the training batches for odds ratios.

Outputs: figures/spc_control_charts.png, figures/root_cause_summary.png,
reports/metrics.json. All data is synthetic; every number comes from the run.
"""

from pathlib import Path
import json
import sys

import matplotlib

matplotlib.use("Agg")  # non-interactive backend, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from utils import (
    BASELINE_DAYS,
    daily_subgroups,
    dispersion_ratio,
    evaluate_model,
    expand_to_weighted_rows,
    fit_binomial_glm,
    group_rate_test,
    individuals_chart,
    load_tables,
    odds_ratio_table,
    p_chart_frame,
    pareto_table,
    prepare_features,
    summarize_signals,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
FIG_DIR = PROJECT_DIR / "figures"
REPORT_DIR = PROJECT_DIR / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.25
DRIFT_CHECK_MACHINE = "M05"   # machine whose temperature is charted
SHIFT_CHECK_MACHINE = "M07"   # machine whose diameter is charted
GROUP_FACTORS = ["shift", "supplier", "machine_id", "operator_id", "line", "product_type"]


def _json_default(obj):
    """Convert numpy scalars so json can serialise them."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    raise TypeError(f"Cannot serialise {type(obj)}")


# ---------------------------------------------------------------------------
# 1. SPC
# ---------------------------------------------------------------------------
def run_spc(batches: pd.DataFrame) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Build the three control charts and summarise their signals."""
    start = batches["production_date"].min()
    baseline_end = start + pd.Timedelta(days=BASELINE_DAYS)
    charts: dict[str, pd.DataFrame] = {}
    results: dict = {"baseline_days": BASELINE_DAYS, "baseline_end_date": str(baseline_end.date())}

    # Daily p-chart (all machines pooled)
    daily = daily_subgroups(batches)
    baseline_n = int((daily["date"] < baseline_end).sum())
    chart, p_bar = p_chart_frame(daily, baseline_n)
    charts["p_chart"] = chart
    results["p_chart_daily"] = {"center_line": p_bar, **summarize_signals(chart, baseline_n)}

    # Individuals charts on batch-level values for one machine each
    for key, machine, column in [
        ("diameter_chart", SHIFT_CHECK_MACHINE, "avg_diameter_mm"),
        ("temperature_chart", DRIFT_CHECK_MACHINE, "temperature_c"),
    ]:
        sub = batches[batches["machine_id"] == machine].sort_values("production_date").reset_index(drop=True)
        n_base = int((sub["production_date"] < baseline_end).sum())
        chart = individuals_chart(sub["production_date"], sub[column], n_base)
        charts[key] = chart
        results[f"{column}_{machine}"] = {
            "machine": machine,
            "center_line": float(chart["center"].iloc[0]),
            "sigma_hat": float(chart["sigma_hat"].iloc[0]),
            "lcl": float(chart["lcl"].iloc[0]),
            "ucl": float(chart["ucl"].iloc[0]),
            **summarize_signals(chart, n_base),
        }

    print("\n=== SPC control charts (limits from baseline period) ===")
    print(f"Baseline: first {BASELINE_DAYS} days (before {baseline_end.date()})")
    for name, res in results.items():
        if isinstance(res, dict):
            print(f"\n{name}:")
            for k, v in res.items():
                print(f"  {k}: {round(v, 5) if isinstance(v, float) else v}")
    return results, charts


# ---------------------------------------------------------------------------
# 2. Root cause: Pareto and group tests
# ---------------------------------------------------------------------------
def run_root_cause(batches: pd.DataFrame, defects: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Pareto tables for defect types and chi-square tests across factor levels."""
    by_count = pareto_table(defects)
    by_cost = pareto_table(defects, "repair_cost_usd")
    print("\n=== Pareto of defect types by count ===")
    print(by_count.round(4).to_string())
    print("\n=== Pareto of defect types by total repair cost (USD) ===")
    print(by_cost.round(4).to_string())

    tests = [group_rate_test(batches, col) for col in GROUP_FACTORS]
    print("\n=== Chi-square tests of equal defect rate across levels (marginal) ===")
    print(pd.DataFrame(tests).round(6).to_string(index=False))

    results = {
        "pareto_by_count": by_count.reset_index().to_dict("records"),
        "pareto_by_cost": by_cost.reset_index().to_dict("records"),
        "group_tests": tests,
    }
    return results, by_cost


# ---------------------------------------------------------------------------
# 3. Model
# ---------------------------------------------------------------------------
def run_model(batches: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Fit logistic regression (train/test by batch) and a binomial GLM for odds ratios."""
    features = prepare_features(batches)
    defects = batches["defects_count"].to_numpy()
    units = batches["units_inspected"].to_numpy()

    idx_train, idx_test = train_test_split(
        np.arange(len(batches)), test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    x_train, x_test = features.iloc[idx_train], features.iloc[idx_test]
    d_train, d_test = defects[idx_train], defects[idx_test]
    u_train, u_test = units[idx_train], units[idx_test]
    train_rate = float(d_train.sum() / u_train.sum())

    # Unit-level logistic regression via weighted rows
    x_rows, y_rows, w_rows = expand_to_weighted_rows(x_train, d_train, u_train)
    model = LogisticRegression(penalty=None, max_iter=2000)
    model.fit(x_rows, y_rows, sample_weight=w_rows)

    train_metrics = evaluate_model(model, x_train, d_train, u_train, train_rate)
    test_metrics = evaluate_model(model, x_test, d_test, u_test, train_rate)

    # Binomial GLM on the training batches for interpretable odds ratios
    glm = fit_binomial_glm(x_train, d_train, u_train)
    odds = odds_ratio_table(glm).sort_values("p_value")
    dispersion = dispersion_ratio(glm)

    print("\n=== Logistic regression: unit-level defect probability ===")
    print(f"Train batches: {len(idx_train)}, test batches: {len(idx_test)} "
          f"(test_size={TEST_SIZE}, random_state={RANDOM_STATE})")
    print(f"Train pooled defect rate (baseline model): {train_rate:.4f}")
    for label, m in [("Train", train_metrics), ("Test", test_metrics)]:
        print(f"{label}: ROC AUC={m['roc_auc']:.4f}, log loss={m['log_loss']:.4f} "
              f"(constant-rate log loss={m['baseline_log_loss']:.4f}), "
              f"observed defects={m['observed_defects']}, expected={m['expected_defects']:.1f}")

    print("\n=== Binomial GLM odds ratios (training batches, 10 smallest p-values) ===")
    print("Units: temp_excess_c per +1 deg C, pressure_dev_0p1bar per +0.1 bar, "
          "diameter_dev_0p01mm per +0.01 mm; dummies vs the reference level.")
    print(odds.head(10).round(4).to_string())
    print(f"\nPearson dispersion (chi2 / df): {dispersion:.3f} "
          "(values well above 1 mean the GLM standard errors are too optimistic)")

    results = {
        "train_batches": int(len(idx_train)),
        "test_batches": int(len(idx_test)),
        "train_pooled_defect_rate": train_rate,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "glm_dispersion": dispersion,
        "odds_ratios_top10": odds.head(10).reset_index().rename(columns={"index": "feature"}).to_dict("records"),
    }
    return results, odds


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_chart(ax, chart: pd.DataFrame, title: str, ylabel: str, baseline_end: pd.Timestamp) -> None:
    """Draw one control chart with limits, signals and the baseline boundary."""
    ax.plot(chart["date"], chart["value"], marker="o", markersize=2.5, linewidth=0.8, color="steelblue")
    ax.plot(chart["date"], chart["center"], color="green", linewidth=1, label="Center line")
    ax.step(chart["date"], chart["ucl"], where="mid", color="firebrick", linestyle="--", linewidth=1, label="UCL / LCL")
    ax.step(chart["date"], chart["lcl"], where="mid", color="firebrick", linestyle="--", linewidth=1)
    sig = chart[chart["signal"]]
    ax.scatter(sig["date"], sig["value"], color="red", s=14, zorder=3, label="Signal")
    ax.axvline(baseline_end, color="gray", linestyle=":", label="End of baseline")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, ncol=4)


def plot_spc(charts: dict[str, pd.DataFrame], baseline_end: pd.Timestamp) -> None:
    """Save the three control charts in one figure."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 11))
    plot_chart(axes[0], charts["p_chart"], "Daily p-chart of defect rate, all machines (synthetic data)",
               "Defect rate", baseline_end)
    plot_chart(axes[1], charts["diameter_chart"],
               f"Individuals chart: batch average diameter, machine {SHIFT_CHECK_MACHINE} (synthetic data)",
               "Diameter (mm)", baseline_end)
    plot_chart(axes[2], charts["temperature_chart"],
               f"Individuals chart: batch temperature, machine {DRIFT_CHECK_MACHINE} (synthetic data)",
               "Temperature (deg C)", baseline_end)
    axes[2].set_xlabel("Production date")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "spc_control_charts.png", dpi=120)
    plt.close(fig)


def plot_root_cause(by_cost: pd.DataFrame, odds: pd.DataFrame) -> None:
    """Save a Pareto chart of repair cost and a forest plot of odds ratios."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Pareto by repair cost
    ax1.bar(by_cost.index, by_cost["value"], color="indianred")
    ax1.set_ylabel("Total repair cost (USD)")
    ax1.set_xlabel("Defect type")
    ax1.tick_params(axis="x", rotation=30)
    ax1.set_title("Pareto of repair cost by defect type (synthetic data)")
    twin = ax1.twinx()
    twin.plot(by_cost.index, by_cost["cumulative_share"] * 100, color="black", marker="o")
    twin.set_ylim(0, 105)
    twin.set_ylabel("Cumulative share (%)")

    # Forest plot: 10 smallest p-values from the GLM
    top = odds.head(10).iloc[::-1]
    pos = np.arange(len(top))
    xerr = np.vstack([top["odds_ratio"] - top["ci_low"], top["ci_high"] - top["odds_ratio"]])
    ax2.errorbar(top["odds_ratio"], pos, xerr=xerr, fmt="o", color="navy", capsize=3)
    ax2.axvline(1.0, color="gray", linestyle="--")
    ax2.set_xscale("log")
    ax2.set_yticks(pos)
    ax2.set_yticklabels(top.index)
    ax2.set_xlabel("Odds ratio (log scale, 95% CI)")
    ax2.set_title("Binomial GLM: 10 smallest p-values (synthetic data)")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "root_cause_summary.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Run SPC, root-cause analysis and the model; save charts and metrics."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        batches, defects = load_tables(DATA_DIR)
    except FileNotFoundError as exc:
        sys.exit(str(exc))

    overall_rate = float(batches["defects_count"].sum() / batches["units_inspected"].sum())
    print("=== Data (synthetic) ===")
    print(f"Batches: {len(batches)}, defect rows: {len(defects)}, overall pooled defect rate: {overall_rate:.4f}")
    print(f"Total repair cost (USD): {defects['repair_cost_usd'].sum():.2f}")

    spc_results, charts = run_spc(batches)
    root_results, by_cost = run_root_cause(batches, defects)
    model_results, odds = run_model(batches)

    baseline_end = pd.Timestamp(spc_results["baseline_end_date"])
    plot_spc(charts, baseline_end)
    plot_root_cause(by_cost, odds)

    metrics = {
        "note": "All data is synthetic, generated by src/data_generator.py (seed 42).",
        "data": {
            "n_batches": int(len(batches)),
            "n_defect_rows": int(len(defects)),
            "overall_pooled_defect_rate": overall_rate,
            "total_repair_cost_usd": float(defects["repair_cost_usd"].sum()),
        },
        "spc": spc_results,
        "root_cause": root_results,
        "model": model_results,
    }
    with open(REPORT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=_json_default)

    print(f"\nCharts saved to: {FIG_DIR}")
    print(f"Metrics saved to: {REPORT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()

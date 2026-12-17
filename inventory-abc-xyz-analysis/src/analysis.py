"""ABC/XYZ classification and reorder point analysis on SYNTHETIC inventory data.

Steps:
  1. Load products and monthly sales.
  2. Classify SKUs by revenue (ABC) and demand variability (XYZ).
  3. Compute safety stock and reorder point per SKU, flag SKUs to replenish.
  4. Print key metrics, save charts to figures/ and metrics to reports/metrics.json.

Run from the project root:  python src/analysis.py
(run  python src/data_generator.py  first to create the CSV files)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: charts are only saved to files
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import POLICIES, add_policy_columns, service_level_z, sku_demand_stats  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
FIG_DIR = PROJECT_DIR / "figures"
REPORT_DIR = PROJECT_DIR / "reports"

SERVICE_LEVEL = 0.95
A_THRESHOLD, B_THRESHOLD = 0.80, 0.95
X_THRESHOLD, Y_THRESHOLD = 0.5, 1.0

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def section(title: str) -> None:
    """Print a section header."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both CSV tables; fail with a clear message if they are missing."""
    products_path = DATA_DIR / "products.csv"
    sales_path = DATA_DIR / "monthly_sales.csv"
    for path in (products_path, sales_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python src/data_generator.py")
    return pd.read_csv(products_path), pd.read_csv(sales_path, parse_dates=["month"])


def save_charts(df: pd.DataFrame) -> None:
    """Save the ABC/XYZ matrix heatmap and the replenishment chart."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    abc_order, xyz_order = ["A", "B", "C"], ["X", "Y", "Z"]

    # 1. Matrix: SKU count per cell, annotated with the revenue share of the cell
    counts = pd.crosstab(df["abc"], df["xyz"]).reindex(index=abc_order, columns=xyz_order,
                                                       fill_value=0)
    rev = df.pivot_table(index="abc", columns="xyz", values="total_revenue",
                         aggfunc="sum").reindex(index=abc_order, columns=xyz_order)
    rev_share = (rev / df["total_revenue"].sum()).fillna(0)
    annot = counts.astype(str) + " SKUs\n" + (rev_share * 100).round(1).astype(str) + "% rev."
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(counts, annot=annot, fmt="", cmap="Blues", cbar_kws={"label": "Number of SKUs"},
                ax=ax)
    ax.set_xlabel("XYZ class (demand variability)")
    ax.set_ylabel("ABC class (revenue contribution)")
    ax.set_title("ABC/XYZ matrix (synthetic data)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "abc_xyz_matrix.png", dpi=120)
    plt.close(fig)

    # 2. Share of SKUs at or below the reorder point, by ABC and XYZ class
    share = (df.groupby(["abc", "xyz"])["needs_replenishment"].mean().mul(100)
             .reset_index(name="share_to_replenish"))
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=share, x="abc", y="share_to_replenish", hue="xyz",
                order=abc_order, hue_order=xyz_order, ax=ax)
    ax.set_xlabel("ABC class")
    ax.set_ylabel("SKUs at or below reorder point (%)")
    ax.set_title("Replenishment need by ABC/XYZ class (synthetic data)")
    ax.legend(title="XYZ class")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "replenishment_by_class.png", dpi=120)
    plt.close(fig)
    print(f"\nSaved 2 charts to {FIG_DIR}")


def main() -> None:
    products, sales = load_data()
    summary = sku_demand_stats(products, sales)
    df = add_policy_columns(summary, SERVICE_LEVEL, A_THRESHOLD, B_THRESHOLD,
                            X_THRESHOLD, Y_THRESHOLD)
    n = len(df)
    total_rev = df["total_revenue"].sum()

    section("Settings")
    print(f"SKUs analysed: {n}")
    print(f"ABC thresholds (cumulative revenue): A < {A_THRESHOLD:.0%}, B < {B_THRESHOLD:.0%}")
    print(f"XYZ thresholds (CV): X <= {X_THRESHOLD}, Y <= {Y_THRESHOLD}, Z above")
    print(f"Target service level: {SERVICE_LEVEL:.0%} (z = {service_level_z(SERVICE_LEVEL):.3f})")

    section("ABC classes")
    abc = df.groupby("abc").agg(skus=("sku_id", "count"), revenue=("total_revenue", "sum"))
    abc["sku_share"] = abc["skus"] / n
    abc["revenue_share"] = abc["revenue"] / total_rev
    print(abc.round(3).to_string())

    section("XYZ classes")
    xyz = df.groupby("xyz").agg(skus=("sku_id", "count"), revenue=("total_revenue", "sum"))
    xyz["sku_share"] = xyz["skus"] / n
    xyz["revenue_share"] = xyz["revenue"] / total_rev
    print(xyz.round(3).to_string())

    section("ABC/XYZ matrix (SKU counts)")
    matrix = pd.crosstab(df["abc"], df["xyz"]).reindex(
        index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0)
    print(matrix.to_string())

    section("Suggested policy per cell")
    for cell, text in POLICIES.items():
        print(f"{cell} ({int((df['cell'] == cell).sum())} SKUs): {text}")

    section("Safety stock and reorder point")
    print(df[["safety_stock", "reorder_point", "current_stock"]].describe().round(1).to_string())
    flagged = df[df["needs_replenishment"]]
    print(f"\nSKUs at or below reorder point: {len(flagged)} of {n} ({len(flagged) / n:.1%})")
    by_class = df.groupby("abc")["needs_replenishment"].agg(["sum", "mean"]).round(3)
    by_class.columns = ["flagged_skus", "flagged_share"]
    print("\nFlagged SKUs by ABC class:")
    print(by_class.to_string())
    shortfall_value = float((df["shortfall_units"] * df["unit_cost"]).sum())
    safety_value = float((df["safety_stock"] * df["unit_cost"]).sum())
    print(f"\nTotal shortfall vs reorder point (units): {df['shortfall_units'].sum():.0f}")
    print(f"Shortfall value at cost: {shortfall_value:,.0f}")
    print(f"Safety stock value at cost: {safety_value:,.0f}")

    section("Top 10 flagged A-class SKUs by shortfall")
    cols = ["sku_id", "category", "cell", "lead_time_days", "current_stock",
            "reorder_point", "shortfall_units"]
    top = flagged[flagged["abc"] == "A"].sort_values("shortfall_units", ascending=False).head(10)
    print(top[cols].to_string(index=False) if len(top) else "No flagged A-class SKUs")

    save_charts(df)

    # Metrics summary
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "n_skus": int(n),
        "service_level": SERVICE_LEVEL,
        "z_score": service_level_z(SERVICE_LEVEL),
        "abc_thresholds": [A_THRESHOLD, B_THRESHOLD],
        "xyz_thresholds": [X_THRESHOLD, Y_THRESHOLD],
        "abc_sku_counts": {k: int(v) for k, v in abc["skus"].items()},
        "abc_revenue_share": {k: float(v) for k, v in abc["revenue_share"].items()},
        "xyz_sku_counts": {k: int(v) for k, v in xyz["skus"].items()},
        "xyz_revenue_share": {k: float(v) for k, v in xyz["revenue_share"].items()},
        "cell_sku_counts": {c: int((df["cell"] == c).sum()) for c in POLICIES},
        "skus_to_replenish": int(len(flagged)),
        "share_to_replenish": float(len(flagged) / n),
        "flagged_by_abc": {k: int(v) for k, v in by_class["flagged_skus"].items()},
        "total_shortfall_units": float(df["shortfall_units"].sum()),
        "shortfall_value_at_cost": shortfall_value,
        "safety_stock_value_at_cost": safety_value,
    }
    with open(REPORT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {REPORT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()

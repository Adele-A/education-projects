"""Exploratory data analysis of the SYNTHETIC product review data.

Run from the project root, after the data has been generated:
    python src/eda.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: charts are only saved to files

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
FIGURES_DIR = PROJECT_DIR / "figures"

SENTIMENT_ORDER = ["negative", "neutral", "positive"]
PALETTE = {"negative": "#c0392b", "neutral": "#95a5a6", "positive": "#27ae60"}
# Products with fewer reviews are left out of the ranking, as their shares are noisy.
MIN_REVIEWS_PER_PRODUCT = 30


def load_data() -> tuple:
    """Load the product and review tables from data/."""
    products_path = DATA_DIR / "products.csv"
    reviews_path = DATA_DIR / "reviews.csv"
    if not products_path.exists() or not reviews_path.exists():
        raise SystemExit("Data files not found. Run: python src/data_generator.py")
    products = pd.read_csv(products_path)
    reviews = pd.read_csv(reviews_path, parse_dates=["review_date"])
    return products, reviews


def prepare_reviews(products: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    """Join product details to reviews and add helper columns."""
    merged = reviews.merge(products, on="product_id", how="left", validate="many_to_one")
    merged["word_count"] = merged["review_text"].str.split().str.len()
    merged["month"] = merged["review_date"].dt.to_period("M")
    merged["is_negative"] = merged["sentiment"].eq("negative")
    return merged


def print_section(title: str) -> None:
    """Print a visible section header."""
    print(f"\n=== {title} ===")


def print_overview(name: str, table: pd.DataFrame) -> None:
    """Print shape, column types and missing values of one table."""
    print_section(f"Overview: {name}")
    print(f"Shape: {table.shape[0]} rows, {table.shape[1]} columns")
    print("\nData types:")
    print(table.dtypes.to_string())
    print("\nMissing values:")
    print(table.isna().sum().to_string())


def print_statistics(products: pd.DataFrame, data: pd.DataFrame) -> None:
    """Print descriptive statistics for numeric and text columns."""
    print_section("Descriptive statistics")
    print("Product price:")
    print(products["price"].describe().round(2).to_string())
    print("\nReview columns:")
    print(data[["rating", "helpful_votes", "word_count"]].describe().round(2).to_string())
    print(f"\nReview dates: {data['review_date'].min():%Y-%m-%d} "
          f"to {data['review_date'].max():%Y-%m-%d}")


def class_balance(data: pd.DataFrame) -> pd.DataFrame:
    """Count reviews and their share for each sentiment."""
    counts = data["sentiment"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
    return pd.DataFrame({"reviews": counts, "share": (counts / len(data)).round(3)})


def category_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarise ratings and negative feedback per category."""
    summary = data.groupby("category").agg(
        reviews=("review_id", "size"),
        mean_rating=("rating", "mean"),
        negative_share=("is_negative", "mean"),
        mean_word_count=("word_count", "mean"),
    )
    return summary.sort_values("negative_share", ascending=False).round(3)


def monthly_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarise review volume and negative share per month."""
    summary = data.groupby("month").agg(
        reviews=("review_id", "size"),
        negative_share=("is_negative", "mean"),
    )
    return summary.round(3)


def worst_products(data: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Rank products with enough reviews by their share of negative reviews."""
    summary = data.groupby(["product_id", "product_name", "category"]).agg(
        reviews=("review_id", "size"),
        mean_rating=("rating", "mean"),
        negative_share=("is_negative", "mean"),
    )
    eligible = summary[summary["reviews"] >= MIN_REVIEWS_PER_PRODUCT]
    ranked = eligible.sort_values(["negative_share", "reviews"], ascending=False)
    return ranked.head(top_n).round(3).reset_index()


def print_duplicate_report(data: pd.DataFrame) -> None:
    """Report repeated review texts, which matter for the train/test split."""
    print_section("Duplicate review texts")
    repeated_rows = data["review_text"].duplicated(keep=False).sum()
    extra_copies = data["review_text"].duplicated().sum()
    labels_per_text = data.groupby("review_text")["sentiment"].nunique()

    print(f"Unique texts: {data['review_text'].nunique()}")
    print(f"Rows sharing their text with another row: {repeated_rows}")
    print(f"Extra copies beyond the first occurrence: {extra_copies}")
    print(f"Texts with more than one sentiment label: {(labels_per_text > 1).sum()}")


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save a figure to figures/ and close it."""
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=120)
    plt.close(fig)
    print(f"Saved figures/{filename}")


def plot_rating_distribution(data: pd.DataFrame) -> None:
    """Bar chart of star ratings, coloured by sentiment."""
    counts = data["rating"].value_counts().reindex(range(1, 6), fill_value=0)
    colors = [PALETTE[name] for name in
              ["negative", "negative", "neutral", "positive", "positive"]]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(counts.index, counts.to_numpy(), color=colors)
    ax.bar_label(bars)
    ax.set_title("Rating distribution (synthetic data)")
    ax.set_xlabel("Star rating")
    ax.set_ylabel("Number of reviews")
    save_figure(fig, "rating_distribution.png")


def plot_sentiment_by_category(data: pd.DataFrame) -> None:
    """Stacked bar chart of sentiment shares within each category."""
    shares = pd.crosstab(data["category"], data["sentiment"], normalize="index")
    shares = shares.reindex(columns=SENTIMENT_ORDER, fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    shares.plot.barh(stacked=True, ax=ax, color=[PALETTE[s] for s in SENTIMENT_ORDER])
    ax.set_title("Sentiment share by category (synthetic data)")
    ax.set_xlabel("Share of reviews")
    ax.set_ylabel("Category")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_figure(fig, "sentiment_by_category.png")


def plot_review_length(data: pd.DataFrame) -> None:
    """Box plot of review length for each sentiment."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=data, x="sentiment", y="word_count", order=SENTIMENT_ORDER,
                hue="sentiment", palette=PALETTE, legend=False, ax=ax)
    ax.set_title("Review length by sentiment (synthetic data)")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Words per review")
    save_figure(fig, "review_length_by_sentiment.png")


def plot_negative_share_over_time(monthly: pd.DataFrame) -> None:
    """Line chart of the monthly share of negative reviews."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(monthly.index.to_timestamp(), monthly["negative_share"],
            marker="o", color=PALETTE["negative"])
    ax.set_title("Monthly share of negative reviews (synthetic data)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Share of negative reviews")
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.autofmt_xdate()
    save_figure(fig, "negative_share_by_month.png")


def main() -> None:
    """Run the full exploratory analysis."""
    products, reviews = load_data()
    data = prepare_reviews(products, reviews)

    print("Exploratory analysis of SYNTHETIC review data")
    print_overview("products.csv", products)
    print_overview("reviews.csv", reviews)
    print_statistics(products, data)

    print_section("Class balance")
    print(class_balance(data).to_string())

    print_section("Summary by category")
    print(category_summary(data).to_string())

    monthly = monthly_summary(data)
    print_section("Summary by month")
    print(monthly.to_string())

    print_section(
        f"Products with the highest negative share "
        f"(at least {MIN_REVIEWS_PER_PRODUCT} reviews)"
    )
    print(worst_products(data).to_string(index=False))

    print_duplicate_report(data)

    print_section("Charts")
    FIGURES_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    plot_rating_distribution(data)
    plot_sentiment_by_category(data)
    plot_review_length(data)
    plot_negative_share_over_time(monthly)


if __name__ == "__main__":
    main()

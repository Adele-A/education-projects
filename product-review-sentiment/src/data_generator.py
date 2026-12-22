"""Generate SYNTHETIC product and review tables for the sentiment project.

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
N_REVIEWS = 5000
PRODUCTS_PER_CATEGORY = 15
RATING_FLIP_SHARE = 0.03  # share of ratings that contradict the review text

CATEGORIES = {
    "Electronics": {
        "items": ["Headphones", "Speaker", "Webcam", "Keyboard", "Charger"],
        "aspects": ["battery life", "sound", "build quality", "setup process",
                    "connection", "design"],
        "price_range": (15, 200),
    },
    "Kitchen": {
        "items": ["Blender", "Kettle", "Toaster", "Coffee Maker", "Air Fryer"],
        "aspects": ["build quality", "heating", "noise level", "cleaning process",
                    "design", "size"],
        "price_range": (20, 150),
    },
    "Sports": {
        "items": ["Yoga Mat", "Water Bottle", "Backpack", "Dumbbell Set", "Tent"],
        "aspects": ["material", "grip", "durability", "size", "weight", "design"],
        "price_range": (10, 120),
    },
    "Home": {
        "items": ["Desk Lamp", "Vacuum Cleaner", "Fan", "Office Chair", "Humidifier"],
        "aspects": ["build quality", "noise level", "assembly process", "design",
                    "size", "performance"],
        "price_range": (15, 180),
    },
}
BRANDS = ["Nordly", "Veltro", "Brightpeak", "Kumo", "Alder", "Zenvik"]

POSITIVE_SENTENCES = [
    "The {aspect} is excellent.",
    "I really love the {aspect}.",
    "The {aspect} exceeded my expectations.",
    "Very happy with the {aspect}.",
    "The {aspect} is better than I hoped.",
    "I have no complaints about the {aspect}.",
    "The {aspect} is not bad at all, actually great.",
    "Great {aspect} for the price.",
    "The {aspect} works really well for me.",
    "I was impressed by the {aspect}.",
]
NEGATIVE_SENTENCES = [
    "The {aspect} is terrible.",
    "I really dislike the {aspect}.",
    "The {aspect} fell short of my expectations.",
    "Very disappointed with the {aspect}.",
    "The {aspect} is worse than I feared.",
    "I have nothing but complaints about the {aspect}.",
    "The {aspect} is not good at all.",
    "Poor {aspect} for the price.",
    "The {aspect} does not work well for me.",
    "I was let down by the {aspect}.",
]
NEUTRAL_SENTENCES = [
    "The {aspect} is okay.",
    "The {aspect} is about average.",
    "Nothing special about the {aspect}.",
    "The {aspect} is acceptable, I guess.",
    "The {aspect} does the job and little more.",
]

# Optional opening and closing phrases, grouped by the tone of the review.
OPENERS = {
    "positive": ["Great purchase.", "So glad I bought this.", "Five minutes in and I was sold.",
                 "Really nice product."],
    "negative": ["Not what I expected.", "I regret buying this.", "Big disappointment.",
                 "Save your money."],
    "neutral": ["Mixed feelings.", "It is fine.", "Some good, some bad."],
    "any": ["Bought this last month.", "Ordered it as a gift.", "I use it almost every day.",
            "This replaced my old one."],
}
CLOSERS = {
    "positive": ["Would buy again.", "Highly recommend it.", "Worth every penny.",
                 "No regrets."],
    "negative": ["Would not buy again.", "I am returning it.", "Do not recommend it.",
                 "Not worth the money."],
    "neutral": ["Might keep it, might not.", "You could do better or worse.",
                "Decent, but not great."],
    "any": ["Delivery was on time.", "The box arrived intact.", "That is my experience so far."],
}


def generate_products(rng: np.random.Generator) -> pd.DataFrame:
    """Create the product catalogue with unique product names."""
    rows = []
    for category, info in CATEGORIES.items():
        names = [f"{brand} {item}" for brand in BRANDS for item in info["items"]]
        chosen = rng.choice(names, size=PRODUCTS_PER_CATEGORY, replace=False)
        low, high = info["price_range"]
        for name in chosen:
            rows.append({
                "product_id": len(rows) + 1,
                "product_name": str(name),
                "category": category,
                "price": round(float(np.floor(rng.uniform(low, high))) + 0.99, 2),
            })
    return pd.DataFrame(rows)


def tone_of(rating: int) -> str:
    """Map a star rating to a sentiment label."""
    if rating >= 4:
        return "positive"
    if rating <= 2:
        return "negative"
    return "neutral"


def pick_phrase(rng: np.random.Generator, phrases: dict, tone: str) -> str:
    """Pick a phrase that matches the tone, or sometimes a tone-free one."""
    pool = phrases["any"] if rng.random() < 0.35 else phrases[tone]
    return str(rng.choice(pool))


def sentence_kinds(rng: np.random.Generator, rating: int) -> list:
    """Decide how many positive, negative and neutral sentences a review has."""
    if rating == 3:
        if rng.random() < 0.5:
            kinds = ["positive", "negative"]
        else:
            kinds = ["neutral"] * int(rng.integers(1, 3))
    else:
        main = tone_of(rating)
        opposite = "negative" if main == "positive" else "positive"
        n_main = int(rng.integers(1, 4))
        kinds = [main] * n_main
        # Moderate ratings (2 and 4) mention a counterpoint more often.
        if rng.random() < (0.35 if rating in (2, 4) else 0.08):
            # Keep the main tone in the majority.
            kinds = [main] * max(n_main, 2) + [opposite]
    rng.shuffle(kinds)
    return kinds


def build_review_text(rng: np.random.Generator, rating: int, category: str) -> str:
    """Assemble a review from templates so that it matches the given rating."""
    pools = {
        "positive": POSITIVE_SENTENCES,
        "negative": NEGATIVE_SENTENCES,
        "neutral": NEUTRAL_SENTENCES,
    }
    kinds = sentence_kinds(rng, rating)
    # Distinct aspects avoid a review contradicting itself about one feature.
    aspects = rng.choice(CATEGORIES[category]["aspects"], size=len(kinds), replace=False)
    sentences = [
        str(rng.choice(pools[kind])).format(aspect=aspect)
        for kind, aspect in zip(kinds, aspects)
    ]
    tone = tone_of(rating)
    if rng.random() < 0.5:
        sentences.insert(0, pick_phrase(rng, OPENERS, tone))
    if rng.random() < 0.5:
        sentences.append(pick_phrase(rng, CLOSERS, tone))
    return " ".join(sentences)


def generate_reviews(rng: np.random.Generator, products: pd.DataFrame) -> pd.DataFrame:
    """Create reviews whose ratings depend on a hidden quality of each product."""
    n_products = len(products)
    quality = np.clip(rng.normal(3.6, 0.6, n_products), 2.2, 4.6)
    popularity = rng.dirichlet(np.full(n_products, 2.0))

    product_index = rng.choice(n_products, size=N_REVIEWS, p=popularity)
    scores = rng.normal(quality[product_index], 1.2)
    ratings = np.clip(np.rint(scores), 1, 5).astype(int)

    categories = products["category"].to_numpy()[product_index]
    texts = [
        build_review_text(rng, int(rating), category)
        for rating, category in zip(ratings, categories)
    ]

    # Simulate mis-clicked ratings: the text stays, the stars are mirrored.
    flipped = (rng.random(N_REVIEWS) < RATING_FLIP_SHARE) & (ratings != 3)
    ratings = np.where(flipped, 6 - ratings, ratings)

    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        rng.integers(0, 731, N_REVIEWS), unit="D"
    )
    helpful = np.minimum(rng.poisson(rng.gamma(0.6, 2.5, N_REVIEWS)), 50)

    reviews = pd.DataFrame({
        "product_id": products["product_id"].to_numpy()[product_index],
        "review_date": dates.strftime("%Y-%m-%d"),
        "rating": ratings,
        "sentiment": [tone_of(int(r)) for r in ratings],
        "review_text": texts,
        "verified_purchase": np.where(rng.random(N_REVIEWS) < 0.8, "yes", "no"),
        "helpful_votes": helpful,
    })
    # Number the reviews in chronological order.
    reviews = reviews.sort_values("review_date", kind="stable").reset_index(drop=True)
    reviews.insert(0, "review_id", np.arange(1, len(reviews) + 1))
    return reviews


def main() -> None:
    """Generate both tables, save them as CSV and print a short summary."""
    rng = np.random.default_rng(SEED)
    products = generate_products(rng)
    reviews = generate_reviews(rng, products)

    os.makedirs(DATA_DIR, exist_ok=True)
    products.to_csv(DATA_DIR / "products.csv", index=False)
    reviews.to_csv(DATA_DIR / "reviews.csv", index=False)

    print("SYNTHETIC data saved to data/")
    print(f"products.csv: {len(products)} rows")
    print(f"reviews.csv: {len(reviews)} rows")
    print("\nSentiment counts:")
    print(reviews["sentiment"].value_counts().to_string())
    print(f"\nDuplicate review texts: {reviews['review_text'].duplicated().sum()}")


if __name__ == "__main__":
    main()

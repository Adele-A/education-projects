"""Tests for the SYNTHETIC data generator.

The tables are built in memory, so no files in data/ are read or written.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from data_generator import (CATEGORIES, N_REVIEWS, PRODUCTS_PER_CATEGORY, SEED,
                            generate_products, generate_reviews, tone_of)


def generate_tables() -> tuple:
    """Build both tables the same way data_generator.main() does."""
    rng = np.random.default_rng(SEED)
    products = generate_products(rng)
    reviews = generate_reviews(rng, products)
    return products, reviews


@pytest.fixture(scope="module")
def tables() -> tuple:
    """Generate the tables once for all tests in this file."""
    return generate_tables()


def test_products_table(tables):
    products, _ = tables

    assert list(products.columns) == [
        "product_id", "product_name", "category", "price"]
    assert len(products) == PRODUCTS_PER_CATEGORY * len(CATEGORIES)
    assert not products.isna().any().any()
    assert products["product_id"].tolist() == list(range(1, len(products) + 1))
    assert products["product_name"].is_unique
    assert products["category"].value_counts().to_dict() == {
        category: PRODUCTS_PER_CATEGORY for category in CATEGORIES}

    for category, info in CATEGORIES.items():
        low, high = info["price_range"]
        prices = products.loc[products["category"] == category, "price"]
        # Prices are a whole number below the upper limit, plus 0.99.
        assert prices.between(low + 0.99, high - 1 + 0.99).all()


def test_reviews_table(tables):
    products, reviews = tables

    assert list(reviews.columns) == [
        "review_id", "product_id", "review_date", "rating", "sentiment",
        "review_text", "verified_purchase", "helpful_votes"]
    assert len(reviews) == N_REVIEWS
    assert not reviews.isna().any().any()
    assert reviews["review_id"].tolist() == list(range(1, N_REVIEWS + 1))
    assert reviews["product_id"].isin(products["product_id"]).all()
    # ISO dates sort and compare correctly as text.
    assert reviews["review_date"].between("2024-01-01", "2025-12-31").all()
    assert reviews["review_date"].is_monotonic_increasing
    assert reviews["rating"].isin([1, 2, 3, 4, 5]).all()
    assert (reviews["sentiment"] == reviews["rating"].map(tone_of)).all()
    assert reviews["review_text"].str.strip().str.len().gt(0).all()
    # No template placeholder such as {aspect} may be left unfilled.
    assert not reviews["review_text"].str.contains("{", regex=False).any()
    assert reviews["verified_purchase"].isin(["yes", "no"]).all()
    assert reviews["helpful_votes"].between(0, 50).all()


def test_generation_is_reproducible(tables):
    products, reviews = tables
    products_again, reviews_again = generate_tables()

    pd.testing.assert_frame_equal(products, products_again)
    pd.testing.assert_frame_equal(reviews, reviews_again)

-- SQL analysis of the SYNTHETIC product review data (SQLite dialect).
-- Tables: products and reviews (see data_description.md).
-- Run with: python src/run_sql.py
--
-- "negative_share" is the share of ALL reviews (neutral included) with
-- sentiment = 'negative'. The labels come from the star rating, not from the model.
-- In SQLite a comparison returns 0 or 1, so AVG(condition) gives a share.

-- Q1: Which categories receive the most negative feedback?
SELECT
    p.category,
    COUNT(*) AS reviews,
    ROUND(AVG(r.rating), 2) AS mean_rating,
    ROUND(AVG(r.sentiment = 'negative'), 3) AS negative_share
FROM reviews AS r
JOIN products AS p ON p.product_id = r.product_id
GROUP BY p.category
ORDER BY AVG(r.sentiment = 'negative') DESC, p.category;

-- Q2: Which products have the highest share of negative reviews?
-- Only products with at least 30 reviews, as small samples give noisy shares.
SELECT
    p.product_id,
    p.product_name,
    p.category,
    COUNT(*) AS reviews,
    ROUND(AVG(r.rating), 2) AS mean_rating,
    ROUND(AVG(r.sentiment = 'negative'), 3) AS negative_share
FROM reviews AS r
JOIN products AS p ON p.product_id = r.product_id
GROUP BY p.product_id, p.product_name, p.category
HAVING COUNT(*) >= 30
ORDER BY AVG(r.sentiment = 'negative') DESC, COUNT(*) DESC, p.product_id
LIMIT 10;

-- Q3: What is the weakest product in each category?
-- Highest negative share among products with at least 30 reviews.
WITH product_stats AS (
    SELECT
        p.category,
        p.product_name,
        p.product_id,
        COUNT(*) AS reviews,
        AVG(r.sentiment = 'negative') AS negative_share
    FROM reviews AS r
    JOIN products AS p ON p.product_id = r.product_id
    GROUP BY p.category, p.product_name, p.product_id
    HAVING COUNT(*) >= 30
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY category
            ORDER BY negative_share DESC, reviews DESC, product_id
        ) AS position
    FROM product_stats
)
SELECT
    category,
    product_name,
    reviews,
    ROUND(negative_share, 3) AS negative_share
FROM ranked
WHERE position = 1
ORDER BY category;

-- Q4: How does the negative share change from quarter to quarter?
WITH quarterly AS (
    SELECT
        substr(review_date, 1, 4) || '-Q' ||
            ((CAST(substr(review_date, 6, 2) AS INTEGER) + 2) / 3) AS quarter,
        COUNT(*) AS reviews,
        AVG(sentiment = 'negative') AS negative_share
    FROM reviews
    GROUP BY quarter
)
SELECT
    quarter,
    reviews,
    ROUND(negative_share, 3) AS negative_share,
    ROUND(negative_share - LAG(negative_share) OVER (ORDER BY quarter), 3)
        AS change_vs_previous
FROM quarterly
ORDER BY quarter;

-- Q5: Which products had a higher negative share in 2025 than in 2024?
-- Only products with at least 15 reviews in each of the two years.
WITH yearly AS (
    SELECT
        product_id,
        SUM(review_date < '2025-01-01') AS reviews_2024,
        SUM(review_date >= '2025-01-01') AS reviews_2025,
        -- CASE without ELSE yields NULL, which AVG ignores.
        AVG(CASE WHEN review_date < '2025-01-01'
                 THEN sentiment = 'negative' END) AS share_2024,
        AVG(CASE WHEN review_date >= '2025-01-01'
                 THEN sentiment = 'negative' END) AS share_2025
    FROM reviews
    GROUP BY product_id
)
SELECT
    p.product_name,
    p.category,
    y.reviews_2024,
    y.reviews_2025,
    ROUND(y.share_2024, 3) AS negative_share_2024,
    ROUND(y.share_2025, 3) AS negative_share_2025,
    ROUND(y.share_2025 - y.share_2024, 3) AS change
FROM yearly AS y
JOIN products AS p ON p.product_id = y.product_id
WHERE y.reviews_2024 >= 15
  AND y.reviews_2025 >= 15
  AND y.share_2025 > y.share_2024
ORDER BY y.share_2025 - y.share_2024 DESC, p.product_id
LIMIT 10;

-- Q6: Which negative reviews did readers find most helpful?
-- A possible reading list for the support team.
SELECT
    r.review_id,
    p.product_name,
    r.review_date,
    r.helpful_votes,
    r.review_text
FROM reviews AS r
JOIN products AS p ON p.product_id = r.product_id
WHERE r.sentiment = 'negative'
ORDER BY r.helpful_votes DESC, r.review_date DESC, r.review_id
LIMIT 10;

-- Q7: Do verified and unverified purchases differ in rating or negative share?
-- The generator assigns this flag at random, so any gap is chance.
SELECT
    verified_purchase,
    COUNT(*) AS reviews,
    ROUND(AVG(rating), 2) AS mean_rating,
    ROUND(AVG(sentiment = 'negative'), 3) AS negative_share
FROM reviews
GROUP BY verified_purchase
ORDER BY verified_purchase;

-- SQL analysis of the SYNTHETIC ad campaign data (SQLite dialect).
-- Tables: touchpoints and conversions, loaded from data/*.csv by src/run_sql.py.
-- Timestamps are text in 'YYYY-MM-DD HH:MM:SS' format, so they sort and compare correctly.
-- Attribution queries use the same rules as src/utils.py: only touches up to the
-- conversion time count, ordered by timestamp and then touchpoint_id.

-- Q1: How large is the dataset, and what are the overall conversion rate, cost and revenue?
SELECT
    COUNT(DISTINCT user_id) AS users,
    COUNT(*) AS touchpoints,
    (SELECT COUNT(*) FROM conversions) AS conversions,
    ROUND(100.0 * (SELECT COUNT(*) FROM conversions) / COUNT(DISTINCT user_id), 1)
        AS conversion_rate_pct,
    ROUND(SUM(cost), 2) AS total_cost,
    (SELECT ROUND(SUM(revenue), 2) FROM conversions) AS total_revenue
FROM touchpoints;

-- Q2: How many touches, users and how much cost does each channel have?
-- conv_rate_reached_pct is the conversion rate of users reached; it is not attribution.
WITH reach AS (
    SELECT
        user_id,
        channel,
        COUNT(*) AS touches,
        SUM(cost) AS cost
    FROM touchpoints
    GROUP BY user_id, channel
)
SELECT
    r.channel,
    SUM(r.touches) AS touches,
    COUNT(*) AS users_reached,
    ROUND(SUM(r.cost), 2) AS total_cost,
    ROUND(100.0 * COUNT(c.user_id) / COUNT(*), 1) AS conv_rate_reached_pct
FROM reach AS r
LEFT JOIN conversions AS c ON c.user_id = r.user_id
GROUP BY r.channel
ORDER BY touches DESC;

-- Q3: How many conversions and how much revenue does each model credit to each channel?
WITH paths AS (
    SELECT
        t.user_id,
        t.channel,
        c.revenue,
        ROW_NUMBER() OVER (
            PARTITION BY t.user_id ORDER BY t.timestamp, t.touchpoint_id
        ) AS position,
        COUNT(*) OVER (PARTITION BY t.user_id) AS path_length
    FROM touchpoints AS t
    JOIN conversions AS c ON c.user_id = t.user_id
    WHERE t.timestamp <= c.conversion_timestamp
),
channels AS (
    SELECT DISTINCT channel FROM touchpoints
)
-- TOTAL() returns 0.0 instead of NULL for a channel without any credit
SELECT
    ch.channel,
    CAST(TOTAL(p.position = 1) AS INTEGER) AS first_conv,
    CAST(TOTAL(p.position = p.path_length) AS INTEGER) AS last_conv,
    ROUND(TOTAL(1.0 / p.path_length), 2) AS linear_conv,
    ROUND(TOTAL(CASE WHEN p.position = 1 THEN p.revenue END), 2) AS first_revenue,
    ROUND(TOTAL(CASE WHEN p.position = p.path_length THEN p.revenue END), 2) AS last_revenue,
    ROUND(TOTAL(p.revenue / p.path_length), 2) AS linear_revenue
FROM channels AS ch
LEFT JOIN paths AS p ON p.channel = ch.channel
GROUP BY ch.channel
ORDER BY linear_revenue DESC;

-- Q4: What are each channel's revenue share and return on ad spend under each model?
-- ROAS is NULL for channels without cost.
WITH paths AS (
    SELECT
        t.user_id,
        t.channel,
        c.revenue,
        ROW_NUMBER() OVER (
            PARTITION BY t.user_id ORDER BY t.timestamp, t.touchpoint_id
        ) AS position,
        COUNT(*) OVER (PARTITION BY t.user_id) AS path_length
    FROM touchpoints AS t
    JOIN conversions AS c ON c.user_id = t.user_id
    WHERE t.timestamp <= c.conversion_timestamp
),
credit AS (
    SELECT
        channel,
        TOTAL(CASE WHEN position = 1 THEN revenue END) AS first_revenue,
        TOTAL(CASE WHEN position = path_length THEN revenue END) AS last_revenue,
        TOTAL(revenue / path_length) AS linear_revenue
    FROM paths
    GROUP BY channel
),
-- Cost includes every touch, also those of users who did not convert
spend AS (
    SELECT channel, SUM(cost) AS cost
    FROM touchpoints
    GROUP BY channel
),
total AS (
    SELECT SUM(revenue) AS revenue FROM conversions
)
SELECT
    s.channel,
    ROUND(100.0 * COALESCE(cr.first_revenue, 0) / total.revenue, 1) AS first_share_pct,
    ROUND(100.0 * COALESCE(cr.last_revenue, 0) / total.revenue, 1) AS last_share_pct,
    ROUND(100.0 * COALESCE(cr.linear_revenue, 0) / total.revenue, 1) AS linear_share_pct,
    ROUND(COALESCE(cr.first_revenue, 0) / NULLIF(s.cost, 0), 2) AS first_roas,
    ROUND(COALESCE(cr.last_revenue, 0) / NULLIF(s.cost, 0), 2) AS last_roas,
    ROUND(COALESCE(cr.linear_revenue, 0) / NULLIF(s.cost, 0), 2) AS linear_roas
FROM spend AS s
LEFT JOIN credit AS cr ON cr.channel = s.channel
CROSS JOIN total
ORDER BY linear_share_pct DESC;

-- Q5: How does the conversion rate change with the number of touchpoints?
WITH journeys AS (
    SELECT user_id, COUNT(*) AS touches, SUM(cost) AS cost
    FROM touchpoints
    GROUP BY user_id
)
SELECT
    j.touches,
    COUNT(*) AS users,
    COUNT(c.user_id) AS conversions,
    ROUND(100.0 * COUNT(c.user_id) / COUNT(*), 1) AS conversion_rate_pct,
    ROUND(AVG(j.cost), 2) AS avg_journey_cost
FROM journeys AS j
LEFT JOIN conversions AS c ON c.user_id = j.user_id
GROUP BY j.touches
ORDER BY j.touches;

-- Q6: Which pairs of first and last channel are most common among converting journeys?
-- A single-touch journey has the same channel in both columns.
WITH paths AS (
    SELECT
        t.user_id,
        t.channel,
        c.revenue,
        ROW_NUMBER() OVER (
            PARTITION BY t.user_id ORDER BY t.timestamp, t.touchpoint_id
        ) AS position,
        COUNT(*) OVER (PARTITION BY t.user_id) AS path_length
    FROM touchpoints AS t
    JOIN conversions AS c ON c.user_id = t.user_id
    WHERE t.timestamp <= c.conversion_timestamp
),
ends AS (
    SELECT
        user_id,
        MAX(CASE WHEN position = 1 THEN channel END) AS first_channel,
        MAX(CASE WHEN position = path_length THEN channel END) AS last_channel,
        MAX(revenue) AS revenue
    FROM paths
    GROUP BY user_id
)
SELECT
    first_channel,
    last_channel,
    COUNT(*) AS conversions,
    ROUND(SUM(revenue), 2) AS revenue
FROM ends
GROUP BY first_channel, last_channel
ORDER BY conversions DESC, revenue DESC, first_channel, last_channel
LIMIT 10;

-- Q7: How do conversion rate and revenue differ by the month in which the journey started?
WITH journeys AS (
    SELECT user_id, STRFTIME('%Y-%m', MIN(timestamp)) AS start_month
    FROM touchpoints
    GROUP BY user_id
)
SELECT
    j.start_month,
    COUNT(*) AS users,
    COUNT(c.user_id) AS conversions,
    ROUND(100.0 * COUNT(c.user_id) / COUNT(*), 1) AS conversion_rate_pct,
    ROUND(TOTAL(c.revenue), 2) AS revenue
FROM journeys AS j
LEFT JOIN conversions AS c ON c.user_id = j.user_id
GROUP BY j.start_month
ORDER BY j.start_month;

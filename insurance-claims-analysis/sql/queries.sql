-- Portfolio questions on the SYNTHETIC car insurance data (SQLite dialect).
-- Tables: policies (one row per policy) and claims (one row per claim),
-- loaded from the CSV files by src/run_sql.py. Dates are 'YYYY-MM-DD' text.
--
-- Definitions:
--   claim frequency = number of claims / exposure in policy years
--   severity        = total claim cost / number of claims
--   loss ratio      = total claim cost / earned premium

-- Setup: one row per policy with its claim totals.
-- Claims are aggregated BEFORE the join, so that exposure and premium are not
-- counted twice for policies with several claims.
CREATE TEMP VIEW policy_experience AS
WITH per_policy AS (
    SELECT
        policy_id,
        COUNT(*)          AS claim_count,
        SUM(claim_amount) AS claim_cost
    FROM claims
    GROUP BY policy_id
)
SELECT
    p.*,
    CASE
        WHEN p.driver_age < 25 THEN '18-24'
        WHEN p.driver_age < 30 THEN '25-29'
        WHEN p.driver_age < 40 THEN '30-39'
        WHEN p.driver_age < 50 THEN '40-49'
        WHEN p.driver_age < 65 THEN '50-64'
        ELSE '65-85'
    END AS age_band,
    p.annual_premium * p.exposure_years AS earned_premium,
    COALESCE(c.claim_count, 0)          AS claim_count,
    COALESCE(c.claim_cost, 0.0)         AS claim_cost
FROM policies AS p
LEFT JOIN per_policy AS c
    ON c.policy_id = p.policy_id;

-- Q1: What are the portfolio totals: policies, exposure, claims, frequency,
-- severity and loss ratio?
SELECT
    COUNT(*)                                                   AS policies,
    ROUND(SUM(exposure_years), 1)                              AS exposure_years,
    SUM(claim_count)                                           AS claims,
    ROUND(SUM(claim_count) / SUM(exposure_years), 4)           AS frequency,
    ROUND(SUM(claim_cost) / NULLIF(SUM(claim_count), 0), 2)    AS severity,
    ROUND(SUM(claim_cost) / SUM(earned_premium), 3)            AS loss_ratio
FROM policy_experience;

-- Q2: How do claim frequency, severity and loss ratio differ by region?
SELECT
    region,
    COUNT(*)                                                   AS policies,
    ROUND(SUM(exposure_years), 1)                              AS exposure_years,
    SUM(claim_count)                                           AS claims,
    ROUND(SUM(claim_count) / SUM(exposure_years), 4)           AS frequency,
    ROUND(SUM(claim_cost) / NULLIF(SUM(claim_count), 0), 2)    AS severity,
    ROUND(SUM(claim_cost) / SUM(earned_premium), 3)            AS loss_ratio
FROM policy_experience
GROUP BY region
ORDER BY frequency DESC;

-- Q3: How does claims experience change with driver age?
SELECT
    age_band,
    COUNT(*)                                                   AS policies,
    ROUND(SUM(exposure_years), 1)                              AS exposure_years,
    SUM(claim_count)                                           AS claims,
    ROUND(SUM(claim_count) / SUM(exposure_years), 4)           AS frequency,
    ROUND(SUM(claim_cost) / NULLIF(SUM(claim_count), 0), 2)    AS severity,
    ROUND(SUM(claim_cost) / SUM(earned_premium), 3)            AS loss_ratio
FROM policy_experience
GROUP BY age_band
ORDER BY age_band;

-- Q4: Do drivers with more prior claims have a higher claim frequency?
SELECT
    prior_claims,
    COUNT(*)                                                   AS policies,
    ROUND(SUM(exposure_years), 1)                              AS exposure_years,
    SUM(claim_count)                                           AS claims,
    ROUND(SUM(claim_count) / SUM(exposure_years), 4)           AS frequency,
    ROUND(SUM(claim_cost) / SUM(earned_premium), 3)            AS loss_ratio
FROM policy_experience
GROUP BY prior_claims
ORDER BY prior_claims;

-- Q5: Which claim types drive the total claim cost?
SELECT
    claim_type,
    COUNT(*)                                                   AS claims,
    ROUND(AVG(claim_amount), 2)                                AS average_amount,
    ROUND(MAX(claim_amount), 2)                                AS largest_amount,
    ROUND(SUM(claim_amount), 2)                                AS total_cost,
    ROUND(SUM(claim_amount) / SUM(SUM(claim_amount)) OVER (), 3) AS share_of_cost
FROM claims
GROUP BY claim_type
ORDER BY SUM(claim_amount) DESC;

-- Q6: How does claim frequency develop by month, allowing for the number of
-- policies covered in each month?
WITH RECURSIVE months(month_start) AS (
    SELECT '2024-01-01'
    UNION ALL
    SELECT date(month_start, '+1 month')
    FROM months
    WHERE month_start < '2024-12-01'
),
bounds AS (
    SELECT month_start, date(month_start, '+1 month', '-1 day') AS month_end
    FROM months
),
monthly_exposure AS (
    -- Covered days of each policy inside the month, in years (2024 has 366 days)
    SELECT
        b.month_start,
        SUM(
            julianday(MIN(p.end_date, b.month_end))
            - julianday(MAX(p.start_date, b.month_start))
            + 1
        ) / 366.0 AS exposure_years
    FROM bounds AS b
    JOIN policies AS p
        ON p.start_date <= b.month_end
       AND p.end_date >= b.month_start
    GROUP BY b.month_start
),
monthly_claims AS (
    SELECT
        date(claim_date, 'start of month') AS month_start,
        COUNT(*)                           AS claims,
        SUM(claim_amount)                  AS claim_cost
    FROM claims
    GROUP BY date(claim_date, 'start of month')
)
SELECT
    substr(e.month_start, 1, 7)                             AS month,
    ROUND(e.exposure_years, 1)                              AS exposure_years,
    COALESCE(c.claims, 0)                                   AS claims,
    ROUND(COALESCE(c.claims, 0) / e.exposure_years, 4)      AS frequency,
    ROUND(COALESCE(c.claim_cost, 0.0), 2)                   AS claim_cost
FROM monthly_exposure AS e
LEFT JOIN monthly_claims AS c
    ON c.month_start = e.month_start
ORDER BY e.month_start;

-- Q7: Which region and vehicle type combinations have the highest loss ratio
-- (only segments with at least 50 policy years)?
SELECT
    region,
    vehicle_type,
    ROUND(SUM(exposure_years), 1)                              AS exposure_years,
    SUM(claim_count)                                           AS claims,
    ROUND(SUM(claim_count) / SUM(exposure_years), 4)           AS frequency,
    ROUND(SUM(claim_cost) / SUM(earned_premium), 3)            AS loss_ratio
FROM policy_experience
GROUP BY region, vehicle_type
HAVING SUM(exposure_years) >= 50
ORDER BY SUM(claim_cost) / SUM(earned_premium) DESC;

-- Q8: Which 10 policies have the highest total claim cost, and what share of
-- the portfolio cost does each of them carry?
WITH ranked AS (
    SELECT
        policy_id,
        driver_age,
        region,
        vehicle_type,
        claim_count,
        claim_cost,
        earned_premium,
        RANK() OVER (ORDER BY claim_cost DESC) AS cost_rank,
        claim_cost / SUM(claim_cost) OVER ()   AS share_of_cost
    FROM policy_experience
)
SELECT
    cost_rank,
    policy_id,
    driver_age,
    region,
    vehicle_type,
    claim_count,
    ROUND(claim_cost, 2)     AS claim_cost,
    ROUND(earned_premium, 2) AS earned_premium,
    ROUND(share_of_cost, 4)  AS share_of_cost
FROM ranked
ORDER BY claim_cost DESC, policy_id
LIMIT 10;

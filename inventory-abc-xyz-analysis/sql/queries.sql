-- SQL analysis for the SYNTHETIC inventory data (SQLite dialect).
-- Tables: products(sku_id, category, unit_cost, unit_price, lead_time_days, current_stock)
--         monthly_sales(sku_id, month, units_sold, revenue)
-- Run with: python src/run_sql.py
-- Note: statements are separated by a semicolon, so comments must not contain one.

-- Q1: How much revenue and how many units does each product category generate, and what is its revenue share?
SELECT
    p.category,
    COUNT(DISTINCT p.sku_id)                                   AS skus,
    SUM(s.units_sold)                                          AS total_units,
    ROUND(SUM(s.revenue), 2)                                   AS total_revenue,
    ROUND(100.0 * SUM(s.revenue) / SUM(SUM(s.revenue)) OVER (), 2) AS revenue_share_pct
FROM monthly_sales AS s
JOIN products AS p ON p.sku_id = s.sku_id
GROUP BY p.category
ORDER BY total_revenue DESC;

-- Q2: How does total revenue develop by year and quarter?
SELECT
    strftime('%Y', month)                                      AS year,
    (CAST(strftime('%m', month) AS INTEGER) + 2) / 3           AS quarter,
    SUM(units_sold)                                            AS total_units,
    ROUND(SUM(revenue), 2)                                     AS total_revenue
FROM monthly_sales
GROUP BY year, quarter
ORDER BY year, quarter;

-- Q3: Which 10 SKUs generate the most revenue, and what is their cumulative revenue share?
WITH sku_rev AS (
    SELECT sku_id, SUM(revenue) AS total_revenue
    FROM monthly_sales
    GROUP BY sku_id
)
SELECT
    r.sku_id,
    p.category,
    ROUND(r.total_revenue, 2) AS total_revenue,
    ROUND(100.0 * SUM(r.total_revenue) OVER (
              ORDER BY r.total_revenue DESC, r.sku_id
              ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
          / SUM(r.total_revenue) OVER (), 2) AS cumulative_share_pct
FROM sku_rev AS r
JOIN products AS p ON p.sku_id = r.sku_id
ORDER BY r.total_revenue DESC, r.sku_id
LIMIT 10;

-- Q4: How many SKUs fall into each ABC class and what share of revenue do they bring (A below 80 percent, B below 95 percent of cumulative revenue before the SKU)?
WITH sku_rev AS (
    SELECT sku_id, SUM(revenue) AS total_revenue
    FROM monthly_sales
    GROUP BY sku_id
),
cum AS (
    SELECT
        sku_id,
        total_revenue,
        SUM(total_revenue) OVER (
            ORDER BY total_revenue DESC, sku_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_revenue,
        SUM(total_revenue) OVER () AS grand_total
    FROM sku_rev
),
abc AS (
    SELECT
        sku_id,
        total_revenue,
        grand_total,
        CASE
            WHEN (cum_revenue - total_revenue) / grand_total < 0.80 THEN 'A'
            WHEN (cum_revenue - total_revenue) / grand_total < 0.95 THEN 'B'
            ELSE 'C'
        END AS abc_class
    FROM cum
)
SELECT
    abc_class,
    COUNT(*)                                            AS skus,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)  AS sku_share_pct,
    ROUND(SUM(total_revenue), 2)                        AS revenue,
    ROUND(100.0 * SUM(total_revenue) / MAX(grand_total), 1) AS revenue_share_pct
FROM abc
GROUP BY abc_class
ORDER BY abc_class;

-- Q5: What does the 3x3 ABC/XYZ matrix look like (SKU counts per cell)? XYZ uses CV squared since SQLite has no standard deviation function (X is CV up to 0.5, Y is CV up to 1.0, Z above).
WITH sku_rev AS (
    SELECT sku_id, SUM(revenue) AS total_revenue
    FROM monthly_sales
    GROUP BY sku_id
),
cum AS (
    SELECT
        sku_id,
        total_revenue,
        SUM(total_revenue) OVER (
            ORDER BY total_revenue DESC, sku_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_revenue,
        SUM(total_revenue) OVER () AS grand_total
    FROM sku_rev
),
abc AS (
    SELECT
        sku_id,
        CASE
            WHEN (cum_revenue - total_revenue) / grand_total < 0.80 THEN 'A'
            WHEN (cum_revenue - total_revenue) / grand_total < 0.95 THEN 'B'
            ELSE 'C'
        END AS abc_class
    FROM cum
),
means AS (
    SELECT sku_id, COUNT(*) AS n_months, AVG(units_sold) AS mean_units
    FROM monthly_sales
    GROUP BY sku_id
),
variance AS (
    SELECT
        m.sku_id,
        m.mean_units,
        SUM((s.units_sold - m.mean_units) * (s.units_sold - m.mean_units))
            / NULLIF(m.n_months - 1, 0) AS var_units
    FROM monthly_sales AS s
    JOIN means AS m ON m.sku_id = s.sku_id
    GROUP BY m.sku_id, m.mean_units, m.n_months
),
xyz AS (
    SELECT
        sku_id,
        CASE
            WHEN mean_units = 0 THEN 'Z'
            WHEN var_units / (mean_units * mean_units) <= 0.25 THEN 'X'
            WHEN var_units / (mean_units * mean_units) <= 1.0  THEN 'Y'
            ELSE 'Z'
        END AS xyz_class
    FROM variance
)
SELECT
    a.abc_class,
    SUM(CASE WHEN x.xyz_class = 'X' THEN 1 ELSE 0 END) AS x_skus,
    SUM(CASE WHEN x.xyz_class = 'Y' THEN 1 ELSE 0 END) AS y_skus,
    SUM(CASE WHEN x.xyz_class = 'Z' THEN 1 ELSE 0 END) AS z_skus,
    COUNT(*)                                           AS total_skus
FROM abc AS a
JOIN xyz AS x ON x.sku_id = a.sku_id
GROUP BY a.abc_class
ORDER BY a.abc_class;

-- Q6: Which categories have the most SKUs whose current stock covers less than their lead time demand?
WITH demand AS (
    SELECT sku_id, AVG(units_sold) AS mean_monthly_units
    FROM monthly_sales
    GROUP BY sku_id
)
SELECT
    p.category,
    COUNT(*) AS skus,
    SUM(CASE WHEN p.current_stock < d.mean_monthly_units * p.lead_time_days / 30.0
             THEN 1 ELSE 0 END) AS skus_below_lead_time_demand,
    ROUND(100.0 * SUM(CASE WHEN p.current_stock < d.mean_monthly_units * p.lead_time_days / 30.0
                           THEN 1 ELSE 0 END) / COUNT(*), 1) AS share_pct,
    ROUND(AVG(p.lead_time_days), 1) AS avg_lead_time_days
FROM products AS p
JOIN demand AS d ON d.sku_id = p.sku_id
GROUP BY p.category
ORDER BY share_pct DESC;

-- Q7: Which SKUs have the most months with zero sales (intermittent demand)?
SELECT
    s.sku_id,
    p.category,
    COUNT(*)                                              AS months,
    SUM(CASE WHEN s.units_sold = 0 THEN 1 ELSE 0 END)     AS zero_sales_months,
    ROUND(AVG(s.units_sold), 1)                           AS mean_monthly_units
FROM monthly_sales AS s
JOIN products AS p ON p.sku_id = s.sku_id
GROUP BY s.sku_id, p.category
HAVING zero_sales_months > 0
ORDER BY zero_sales_months DESC, s.sku_id
LIMIT 10;

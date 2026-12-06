-- SQL analysis for the SYNTHETIC manufacturing defect project (SQLite dialect).
--
-- Tables (loaded from the CSV files by src/run_sql.py):
--   production_batches(batch_id, production_date, shift, line, machine_id, operator_id,
--                      supplier, product_type, units_inspected, defects_count, defect_rate,
--                      temperature_c, pressure_bar, avg_diameter_mm)
--   defects(defect_id, batch_id, defect_type, severity, repair_cost_usd)
--
-- Rates are pooled: total defects divided by total units inspected.
-- production_date is stored as text in YYYY-MM-DD format.

-- Q1: What is the pooled defect rate for each shift?
SELECT
    shift,
    COUNT(*) AS batches,
    SUM(units_inspected) AS units,
    SUM(defects_count) AS defects,
    ROUND(1.0 * SUM(defects_count) / SUM(units_inspected), 4) AS defect_rate
FROM production_batches
GROUP BY shift
ORDER BY defect_rate DESC;

-- Q2: What is the pooled defect rate for each material supplier?
SELECT
    supplier,
    COUNT(*) AS batches,
    SUM(units_inspected) AS units,
    SUM(defects_count) AS defects,
    ROUND(1.0 * SUM(defects_count) / SUM(units_inspected), 4) AS defect_rate
FROM production_batches
GROUP BY supplier
ORDER BY defect_rate DESC;

-- Q3: Which five machines have the highest pooled defect rate?
SELECT
    machine_id,
    line,
    COUNT(*) AS batches,
    SUM(defects_count) AS defects,
    ROUND(1.0 * SUM(defects_count) / SUM(units_inspected), 4) AS defect_rate
FROM production_batches
GROUP BY machine_id, line
ORDER BY defect_rate DESC
LIMIT 5;

-- Q4: How many defects, how much repair cost and what share of total cost does each defect type account for?
SELECT
    defect_type,
    COUNT(*) AS defects,
    ROUND(SUM(repair_cost_usd), 2) AS total_cost_usd,
    ROUND(AVG(repair_cost_usd), 2) AS avg_cost_usd,
    ROUND(100.0 * SUM(repair_cost_usd) / SUM(SUM(repair_cost_usd)) OVER (), 1) AS cost_share_pct
FROM defects
GROUP BY defect_type
ORDER BY total_cost_usd DESC;

-- Q5: How does the pooled defect rate develop month by month?
SELECT
    SUBSTR(production_date, 1, 7) AS month,
    SUM(units_inspected) AS units,
    SUM(defects_count) AS defects,
    ROUND(1.0 * SUM(defects_count) / SUM(units_inspected), 4) AS defect_rate
FROM production_batches
GROUP BY SUBSTR(production_date, 1, 7)
ORDER BY month;

-- Q6: Which operators have a pooled defect rate above the overall rate, and by how much?
SELECT
    operator_id,
    SUM(units_inspected) AS units,
    SUM(defects_count) AS defects,
    ROUND(1.0 * SUM(defects_count) / SUM(units_inspected), 4) AS defect_rate,
    ROUND(1.0 * SUM(defects_count) / SUM(units_inspected)
          - (SELECT 1.0 * SUM(defects_count) / SUM(units_inspected) FROM production_batches), 4) AS diff_vs_overall
FROM production_batches
GROUP BY operator_id
HAVING 1.0 * SUM(defects_count) / SUM(units_inspected)
       > (SELECT 1.0 * SUM(defects_count) / SUM(units_inspected) FROM production_batches)
ORDER BY defect_rate DESC;

-- Q7: How does the defect type mix differ by supplier (defect counts per type)?
SELECT
    b.supplier,
    COUNT(*) AS defects,
    SUM(CASE WHEN d.defect_type = 'Scratch' THEN 1 ELSE 0 END) AS scratch,
    SUM(CASE WHEN d.defect_type = 'Dimensional' THEN 1 ELSE 0 END) AS dimensional,
    SUM(CASE WHEN d.defect_type = 'Crack' THEN 1 ELSE 0 END) AS crack,
    SUM(CASE WHEN d.defect_type = 'Porosity' THEN 1 ELSE 0 END) AS porosity,
    SUM(CASE WHEN d.defect_type = 'Discoloration' THEN 1 ELSE 0 END) AS discoloration
FROM defects AS d
JOIN production_batches AS b ON b.batch_id = d.batch_id
GROUP BY b.supplier
ORDER BY defects DESC;

-- Q8: How does the pooled defect rate change with process temperature band?
SELECT
    CASE
        WHEN temperature_c < 198 THEN '1: below 198'
        WHEN temperature_c < 202 THEN '2: 198 to 202'
        WHEN temperature_c < 205 THEN '3: 202 to 205'
        ELSE '4: 205 and above'
    END AS temperature_band,
    COUNT(*) AS batches,
    SUM(units_inspected) AS units,
    ROUND(1.0 * SUM(defects_count) / SUM(units_inspected), 4) AS defect_rate
FROM production_batches
GROUP BY temperature_band
ORDER BY temperature_band;

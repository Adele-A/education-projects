-- Analytical queries over the SYNTHETIC bike rentals data (SQLite dialect).
-- Table: bike_rentals (one row per hour, loaded from data/bike_rentals.csv).
-- Run them with: python src/run_sql.py
-- Each query starts with a one-line "-- Q<n>:" description and ends with a semicolon.

-- Q1: How does average hourly demand differ by hour between working and non-working days?
SELECT
    hour,
    ROUND(AVG(CASE WHEN working_day = 1 THEN total_rentals END), 1) AS avg_working_day,
    ROUND(AVG(CASE WHEN working_day = 0 THEN total_rentals END), 1) AS avg_non_working_day
FROM bike_rentals
GROUP BY hour
ORDER BY hour;

-- Q2: How does average demand in each weather category compare with clear weather?
WITH by_weather AS (
    SELECT
        weather,
        COUNT(*) AS hours,
        AVG(casual) AS avg_casual,
        AVG(registered) AS avg_registered,
        AVG(total_rentals) AS avg_total
    FROM bike_rentals
    GROUP BY weather
)
SELECT
    weather,
    hours,
    ROUND(avg_casual, 1) AS avg_casual,
    ROUND(avg_registered, 1) AS avg_registered,
    ROUND(avg_total, 1) AS avg_total,
    ROUND(100.0 * avg_total
          / (SELECT avg_total FROM by_weather WHERE weather = 'clear'), 1) AS pct_of_clear
FROM by_weather
ORDER BY avg_total DESC;

-- Q3: How do daily demand and the casual share differ between working days, weekends and holidays?
SELECT
    CASE
        WHEN is_holiday = 1 THEN 'holiday'
        WHEN is_weekend = 1 THEN 'weekend'
        ELSE 'working_day'
    END AS day_type,
    COUNT(DISTINCT DATE(datetime)) AS days,
    ROUND(1.0 * SUM(total_rentals) / COUNT(DISTINCT DATE(datetime)), 1) AS avg_daily_rentals,
    ROUND(100.0 * SUM(casual) / SUM(total_rentals), 1) AS casual_share_pct
FROM bike_rentals
GROUP BY day_type
ORDER BY avg_daily_rentals DESC;

-- Q4: How does average daily demand change from month to month?
-- Daily averages are compared because the last month is incomplete.
WITH monthly AS (
    SELECT
        STRFTIME('%Y-%m', datetime) AS year_month,
        COUNT(DISTINCT DATE(datetime)) AS days,
        SUM(total_rentals) AS rentals
    FROM bike_rentals
    GROUP BY year_month
)
SELECT
    year_month,
    days,
    rentals,
    ROUND(1.0 * rentals / days, 1) AS avg_daily_rentals,
    ROUND(100.0 * ((1.0 * rentals / days)
          / LAG(1.0 * rentals / days) OVER (ORDER BY year_month) - 1), 1) AS change_pct
FROM monthly
ORDER BY year_month;

-- Q5: Which are the three busiest hours of the day for working and non-working days?
WITH hourly AS (
    SELECT working_day, hour, AVG(total_rentals) AS avg_total
    FROM bike_rentals
    GROUP BY working_day, hour
),
ranked AS (
    SELECT
        working_day,
        hour,
        avg_total,
        ROW_NUMBER() OVER (PARTITION BY working_day ORDER BY avg_total DESC) AS peak_rank
    FROM hourly
)
SELECT
    CASE working_day WHEN 1 THEN 'working' ELSE 'non_working' END AS day_type,
    peak_rank,
    hour,
    ROUND(avg_total, 1) AS avg_total
FROM ranked
WHERE peak_rank <= 3
ORDER BY working_day DESC, peak_rank;

-- Q6: Does weather affect commute-peak hours differently from other hours?
-- Each hour is compared with the clear-weather average for the same day type and hour,
-- so that differences in when each weather type occurs do not distort the ratio.
WITH clear_profile AS (
    SELECT working_day, hour, AVG(total_rentals) AS expected_clear
    FROM bike_rentals
    WHERE weather = 'clear'
    GROUP BY working_day, hour
)
SELECT
    CASE
        WHEN r.working_day = 1 AND r.hour IN (7, 8, 9, 17, 18) THEN 'commute_peak'
        ELSE 'other_hours'
    END AS period,
    r.weather,
    COUNT(*) AS hours,
    ROUND(100.0 * SUM(r.total_rentals) / SUM(c.expected_clear), 1) AS pct_of_clear_profile
FROM bike_rentals AS r
JOIN clear_profile AS c
    ON c.working_day = r.working_day AND c.hour = r.hour
GROUP BY period, r.weather
ORDER BY period, pct_of_clear_profile DESC;

-- Q7: How do demand and the casual share vary across feels-like temperature bands?
SELECT
    CASE
        WHEN feels_like_c < 5 THEN 'below 5 C'
        WHEN feels_like_c < 10 THEN '5 to 10 C'
        WHEN feels_like_c < 15 THEN '10 to 15 C'
        WHEN feels_like_c < 20 THEN '15 to 20 C'
        WHEN feels_like_c < 25 THEN '20 to 25 C'
        WHEN feels_like_c < 30 THEN '25 to 30 C'
        ELSE '30 C and above'
    END AS feels_like_band,
    COUNT(*) AS hours,
    ROUND(AVG(total_rentals), 1) AS avg_total,
    ROUND(100.0 * SUM(casual) / SUM(total_rentals), 1) AS casual_share_pct
FROM bike_rentals
GROUP BY feels_like_band
ORDER BY MIN(feels_like_c);

-- Q8: Which ten days had the most rentals, and what were their conditions?
SELECT
    DATE(datetime) AS rental_date,
    weekday,
    SUM(total_rentals) AS daily_rentals,
    ROUND(AVG(feels_like_c), 1) AS avg_feels_like_c,
    SUM(CASE WHEN weather IN ('light_rain', 'heavy_rain') THEN 1 ELSE 0 END) AS rain_hours
FROM bike_rentals
GROUP BY rental_date, weekday
ORDER BY daily_rentals DESC
LIMIT 10;

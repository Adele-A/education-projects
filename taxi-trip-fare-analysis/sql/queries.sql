-- SQL analysis of the SYNTHETIC taxi data (SQLite dialect).
-- Tables: trips (data/trips.csv) and zones (data/zones.csv).
-- Run with: python src/run_sql.py
-- Window functions require SQLite 3.25 or newer.

-- Q1: How do trip volume, fare, distance and duration differ by pickup zone?
SELECT
    z.zone_name AS pickup_zone,
    z.zone_type,
    COUNT(*) AS trips,
    ROUND(AVG(t.fare_amount), 2) AS avg_fare,
    ROUND(AVG(t.trip_distance_km), 2) AS avg_distance_km,
    ROUND(AVG(t.duration_min), 1) AS avg_duration_min
FROM trips AS t
JOIN zones AS z ON z.zone_id = t.pickup_zone_id
GROUP BY z.zone_id, z.zone_name, z.zone_type
ORDER BY trips DESC, pickup_zone;

-- Q2: What are the five busiest pickup hours on weekdays and on weekends,
-- and how fast is traffic in those hours?
WITH labelled AS (
    SELECT
        -- strftime('%w') returns 0 for Sunday and 6 for Saturday
        CASE WHEN strftime('%w', pickup_datetime) IN ('0', '6')
             THEN 'weekend' ELSE 'weekday' END AS day_type,
        CAST(strftime('%H', pickup_datetime) AS INTEGER) AS pickup_hour,
        trip_distance_km,
        duration_min
    FROM trips
),
hourly AS (
    SELECT
        day_type,
        pickup_hour,
        COUNT(*) AS trips,
        -- Share within the day type, so weekdays and weekends are comparable
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY day_type) AS share_pct,
        -- Total distance over total time (not a median of trip speeds)
        SUM(trip_distance_km) / (SUM(duration_min) / 60.0) AS speed_kmh
    FROM labelled
    GROUP BY day_type, pickup_hour
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY day_type ORDER BY trips DESC, pickup_hour
        ) AS demand_rank
    FROM hourly
)
SELECT
    day_type,
    demand_rank,
    pickup_hour,
    trips,
    ROUND(share_pct, 1) AS share_pct,
    ROUND(speed_kmh, 1) AS speed_kmh
FROM ranked
WHERE demand_rank <= 5
ORDER BY day_type, demand_rank;

-- Q3: Which routes are the most frequent, and how much do their fares vary?
SELECT
    pu.zone_name AS pickup_zone,
    dz.zone_name AS dropoff_zone,
    COUNT(*) AS trips,
    ROUND(MIN(t.fare_amount), 2) AS min_fare,
    ROUND(AVG(t.fare_amount), 2) AS avg_fare,
    ROUND(MAX(t.fare_amount), 2) AS max_fare,
    ROUND(AVG(t.duration_min), 1) AS avg_duration_min
FROM trips AS t
JOIN zones AS pu ON pu.zone_id = t.pickup_zone_id
JOIN zones AS dz ON dz.zone_id = t.dropoff_zone_id
GROUP BY t.pickup_zone_id, t.dropoff_zone_id, pu.zone_name, dz.zone_name
ORDER BY trips DESC, pickup_zone, dropoff_zone
LIMIT 10;

-- Q4: How do airport routes compare with city routes on fare and fare per km?
SELECT
    CASE WHEN pu.zone_type = 'airport' OR dz.zone_type = 'airport'
         THEN 'airport' ELSE 'city' END AS route_type,
    COUNT(*) AS trips,
    ROUND(AVG(t.fare_amount), 2) AS avg_fare,
    ROUND(AVG(t.trip_distance_km), 2) AS avg_distance_km,
    -- Total fare over total distance, so very short trips do not dominate
    ROUND(SUM(t.fare_amount) / SUM(t.trip_distance_km), 2) AS fare_per_km
FROM trips AS t
JOIN zones AS pu ON pu.zone_id = t.pickup_zone_id
JOIN zones AS dz ON dz.zone_id = t.dropoff_zone_id
GROUP BY route_type
ORDER BY route_type;

-- Q5: What is the median fare by pickup zone type?
-- SQLite has no built-in MEDIAN, so the middle row(s) are averaged.
WITH ordered AS (
    SELECT
        z.zone_type,
        t.fare_amount,
        ROW_NUMBER() OVER (
            PARTITION BY z.zone_type ORDER BY t.fare_amount
        ) AS row_num,
        COUNT(*) OVER (PARTITION BY z.zone_type) AS group_size
    FROM trips AS t
    JOIN zones AS z ON z.zone_id = t.pickup_zone_id
)
SELECT
    zone_type,
    group_size AS trips,
    ROUND(AVG(fare_amount), 2) AS median_fare
FROM ordered
-- Integer division picks one middle row (odd size) or two (even size)
WHERE row_num IN ((group_size + 1) / 2, (group_size + 2) / 2)
GROUP BY zone_type, group_size
ORDER BY median_fare DESC, zone_type;

-- Q6: How do trip counts and total fares develop month by month?
WITH monthly AS (
    SELECT
        strftime('%Y-%m', pickup_datetime) AS month,
        COUNT(*) AS trips,
        SUM(fare_amount) AS total_fare
    FROM trips
    GROUP BY month
)
SELECT
    month,
    trips,
    ROUND(total_fare, 2) AS total_fare,
    ROUND(SUM(total_fare) OVER (ORDER BY month), 2) AS running_total_fare
FROM monthly
ORDER BY month;

-- Q7: How do payment types differ in trip share and recorded tips?
-- Cash tips are not recorded in this data, so zero does not mean "no tip".
SELECT
    payment_type,
    COUNT(*) AS trips,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct,
    ROUND(100.0 * AVG(tip_amount > 0), 1) AS trips_with_tip_pct,
    ROUND(100.0 * SUM(tip_amount) / SUM(fare_amount), 1) AS tip_to_fare_pct
FROM trips
GROUP BY payment_type
ORDER BY trips DESC, payment_type;

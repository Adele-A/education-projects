-- SQL analysis for the SYNTHETIC Online Course Engagement data (SQLite dialect).
-- Tables: learners, courses, enrollments (loaded from the CSV files in data/).
-- Run with: python src/run_sql.py
-- Each query is preceded by a comment line starting with "-- Q<n>:".
-- Note for the script: statements are split on the semicolon character,
-- so comments must not contain that character.

-- Q1: What does the completion funnel look like (enrolled, started, 25%, 50%, 75%, completed)?
SELECT 1 AS step, 'Enrolled' AS stage, COUNT(*) AS n_enrollments,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM enrollments), 1) AS pct_of_enrolled
FROM enrollments
UNION ALL
SELECT 2, 'Started (>= 1 lesson)', SUM(lessons_completed >= 1),
       ROUND(100.0 * SUM(lessons_completed >= 1) / (SELECT COUNT(*) FROM enrollments), 1)
FROM enrollments
UNION ALL
SELECT 3, 'Reached 25%', SUM(progress_pct >= 25),
       ROUND(100.0 * SUM(progress_pct >= 25) / (SELECT COUNT(*) FROM enrollments), 1)
FROM enrollments
UNION ALL
SELECT 4, 'Reached 50%', SUM(progress_pct >= 50),
       ROUND(100.0 * SUM(progress_pct >= 50) / (SELECT COUNT(*) FROM enrollments), 1)
FROM enrollments
UNION ALL
SELECT 5, 'Reached 75%', SUM(progress_pct >= 75),
       ROUND(100.0 * SUM(progress_pct >= 75) / (SELECT COUNT(*) FROM enrollments), 1)
FROM enrollments
UNION ALL
SELECT 6, 'Completed', SUM(completed = 1),
       ROUND(100.0 * SUM(completed = 1) / (SELECT COUNT(*) FROM enrollments), 1)
FROM enrollments
ORDER BY step;

-- Q2: How does the completion rate differ by learner device?
SELECT l.device,
       COUNT(*) AS n_enrollments,
       ROUND(AVG(e.completed), 3) AS completion_rate,
       ROUND(AVG(e.first_week_sessions), 2) AS avg_first_week_sessions
FROM enrollments AS e
JOIN learners AS l ON l.learner_id = e.learner_id
GROUP BY l.device
ORDER BY completion_rate DESC;

-- Q3: Which combinations of acquisition channel and prior experience complete most often (at least 40 enrollments)?
SELECT l.acquisition_channel,
       l.prior_experience,
       COUNT(*) AS n_enrollments,
       ROUND(AVG(e.completed), 3) AS completion_rate
FROM enrollments AS e
JOIN learners AS l ON l.learner_id = e.learner_id
GROUP BY l.acquisition_channel, l.prior_experience
HAVING COUNT(*) >= 40
ORDER BY completion_rate DESC, n_enrollments DESC;

-- Q4: Which courses have the highest and lowest engagement (course-level metrics)?
SELECT c.course_id,
       c.title,
       c.difficulty,
       c.is_free,
       COUNT(*) AS n_enrollments,
       ROUND(AVG(e.completed), 3) AS completion_rate,
       ROUND(AVG(e.progress_pct), 1) AS avg_progress_pct,
       ROUND(AVG(e.first_week_sessions), 2) AS avg_first_week_sessions,
       ROUND(AVG(e.watch_minutes), 0) AS avg_watch_minutes
FROM enrollments AS e
JOIN courses AS c ON c.course_id = e.course_id
GROUP BY c.course_id, c.title, c.difficulty, c.is_free
ORDER BY completion_rate DESC, n_enrollments DESC
LIMIT 10;

-- Q5: How does first-week activity relate to completion (sessions grouped into buckets)?
SELECT CASE
         WHEN first_week_sessions = 0 THEN '0 sessions'
         WHEN first_week_sessions <= 2 THEN '1-2 sessions'
         WHEN first_week_sessions <= 4 THEN '3-4 sessions'
         ELSE '5+ sessions'
       END AS first_week_bucket,
       COUNT(*) AS n_enrollments,
       ROUND(AVG(completed), 3) AS completion_rate,
       ROUND(1.0 - AVG(completed), 3) AS dropout_rate
FROM enrollments
GROUP BY first_week_bucket
ORDER BY MIN(first_week_sessions);

-- Q6: How do course category and free vs. paid pricing combine in their completion rates?
SELECT c.category,
       CASE WHEN c.is_free = 1 THEN 'Free' ELSE 'Paid' END AS pricing,
       COUNT(*) AS n_enrollments,
       ROUND(AVG(e.completed), 3) AS completion_rate
FROM enrollments AS e
JOIN courses AS c ON c.course_id = e.course_id
GROUP BY c.category, pricing
ORDER BY c.category, pricing;

-- Q7: In which course week do dropouts leave, and what is the cumulative share?
SELECT CAST(dropout_week AS INTEGER) AS dropout_week,
       COUNT(*) AS n_dropouts,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct_of_dropouts,
       ROUND(100.0 * SUM(COUNT(*)) OVER (ORDER BY CAST(dropout_week AS INTEGER))
             / SUM(COUNT(*)) OVER (), 1) AS cumulative_pct
FROM enrollments
WHERE completed = 0 AND dropout_week IS NOT NULL
GROUP BY CAST(dropout_week AS INTEGER)
ORDER BY dropout_week;

-- Q8: How do enrollment volume and completion rate develop by enrollment month (first 12 months)?
SELECT strftime('%Y-%m', enroll_date) AS enroll_month,
       COUNT(*) AS n_enrollments,
       ROUND(AVG(completed), 3) AS completion_rate,
       ROUND(AVG(first_week_sessions), 2) AS avg_first_week_sessions
FROM enrollments
GROUP BY enroll_month
ORDER BY enroll_month
LIMIT 12;

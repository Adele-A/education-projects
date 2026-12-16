"""Tests for the SYNTHETIC data generator (columns, row counts, value ranges).

The tables are generated in memory with the generator's own functions and
seed, so the tests do not need data/ files or figures.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import data_generator as dg  # noqa: E402


def make_tables(seed: int = dg.SEED) -> dict:
    """Generate all three tables in memory (no files are written)."""
    rng = np.random.default_rng(seed)
    courses = dg.generate_courses(rng)
    learners, motivation = dg.generate_learners(rng)
    enrollments = dg.generate_enrollments(rng, learners, courses, motivation)
    return {"learners": learners, "courses": courses, "enrollments": enrollments}


@pytest.fixture(scope="module")
def tables() -> dict:
    return make_tables()


def test_columns_and_row_counts(tables):
    assert list(tables["learners"].columns) == [
        "learner_id", "signup_date", "country", "age", "device",
        "acquisition_channel", "prior_experience"]
    assert list(tables["courses"].columns) == [
        "course_id", "title", "category", "difficulty", "duration_weeks",
        "n_lessons", "is_free", "price_usd"]
    assert list(tables["enrollments"].columns) == [
        "enrollment_id", "learner_id", "course_id", "enroll_date",
        "first_week_sessions", "n_sessions", "lessons_completed", "progress_pct",
        "watch_minutes", "quiz_avg_score", "forum_posts", "completed",
        "dropout_week"]
    assert len(tables["learners"]) == dg.N_LEARNERS
    assert len(tables["courses"]) == len(dg.COURSE_CATALOG) == 20
    assert len(tables["enrollments"]) == dg.N_ENROLLMENTS


def test_keys_and_foreign_keys(tables):
    learners, courses, enr = (tables["learners"], tables["courses"],
                              tables["enrollments"])
    assert learners["learner_id"].is_unique
    assert courses["course_id"].is_unique
    assert enr["enrollment_id"].is_unique
    assert enr["learner_id"].isin(learners["learner_id"]).all()
    assert enr["course_id"].isin(courses["course_id"]).all()
    # Each (learner, course) pair appears at most once
    assert not enr.duplicated(["learner_id", "course_id"]).any()


def test_learner_and_course_value_ranges(tables):
    learners, courses = tables["learners"], tables["courses"]
    assert learners["age"].between(18, 65).all()
    assert set(learners["device"]) <= set(dg.DEVICES)
    assert set(learners["country"]) <= set(dg.COUNTRIES)
    assert set(learners["prior_experience"]) <= set(dg.EXPERIENCE_LEVELS)
    signup = pd.to_datetime(learners["signup_date"])
    assert signup.min() >= dg.SIGNUP_START and signup.max() <= dg.SIGNUP_END

    assert courses["is_free"].isin([0, 1]).all()
    assert (courses.loc[courses["is_free"] == 1, "price_usd"] == 0).all()
    assert courses.loc[courses["is_free"] == 0, "price_usd"].isin(
        [29, 49, 79, 99, 149]).all()
    for _, row in courses.iterrows():
        w_min, w_max, l_min, l_max = dg.COURSE_SIZE[row["difficulty"]]
        assert w_min <= row["duration_weeks"] <= w_max
        assert l_min <= row["n_lessons"] <= l_max


def test_enrollment_value_ranges(tables):
    enr = tables["enrollments"]
    merged = (enr.merge(tables["courses"], on="course_id")
                 .merge(tables["learners"], on="learner_id"))
    assert (enr["first_week_sessions"] >= 0).all()
    assert (enr["forum_posts"] >= 0).all()
    assert (enr["watch_minutes"] >= 0).all()
    assert enr["progress_pct"].between(0, 100).all()
    assert enr["quiz_avg_score"].dropna().between(0, 100).all()
    assert (merged["lessons_completed"] <= merged["n_lessons"]).all()
    # Enrollment happens 0 to 90 days after signup
    delay = (pd.to_datetime(merged["enroll_date"])
             - pd.to_datetime(merged["signup_date"])).dt.days
    assert delay.between(0, dg.MAX_ENROLL_DELAY_DAYS).all()
    # Ids are assigned in order of enrollment date
    assert enr["enrollment_id"].tolist() == list(range(1, len(enr) + 1))
    assert pd.to_datetime(enr["enroll_date"]).is_monotonic_increasing


def test_outcome_consistency(tables):
    enr = tables["enrollments"].merge(tables["courses"], on="course_id")
    done = enr["completed"] == 1
    assert enr["completed"].isin([0, 1]).all()
    assert (enr.loc[done, "progress_pct"] == 100).all()
    assert (enr.loc[~done, "progress_pct"] < 100).all()
    assert (enr["n_sessions"] >= enr["first_week_sessions"]).all()
    # dropout_week is empty for completers and within the course length otherwise
    assert enr.loc[done, "dropout_week"].isna().all()
    weeks = enr.loc[~done, "dropout_week"]
    assert weeks.notna().all()
    assert (weeks >= 1).all()
    assert (weeks.astype(int) <= enr.loc[~done, "duration_weeks"]).all()
    # Quiz score is missing when fewer than 3 lessons were completed
    assert enr.loc[enr["lessons_completed"] < 3, "quiz_avg_score"].isna().all()


def test_generation_is_deterministic(tables):
    again = make_tables()
    for name in tables:
        pd.testing.assert_frame_equal(tables[name], again[name])

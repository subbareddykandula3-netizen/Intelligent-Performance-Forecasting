"""
Automated Test Suite (12 Test Cases) covering normal inputs, missing values,
invalid inputs, extreme values, edge cases, batch prediction, and model behavior.
"""

from __future__ import annotations

import io
from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import load_model_bundle, predict_batch, predict_student
from utils.data_processing import (
    FEATURE_COLUMNS,
    assess_risk,
    classify_performance,
    clean_dataset,
    generate_recommendations,
    load_dataset,
    validate_student_input,
)


@pytest.fixture(scope="module")
def model_bundle():
    return load_model_bundle()


def make_valid_student(**overrides):
    base = {
        "attendance_pct": 85.0,
        "previous_marks": 78.0,
        "assignment_score": 82.0,
        "study_hours_per_week": 16.0,
        "participation_score": 75.0,
        "math_score": 76.0,
        "science_score": 79.0,
        "english_score": 81.0,
        "computing_score": 84.0,
    }
    base.update(overrides)
    return base


# TC01: Normal high-performing student prediction
def test_tc01_normal_high_performer(model_bundle):
    student = make_valid_student(
        attendance_pct=96,
        previous_marks=92,
        assignment_score=94,
        study_hours_per_week=25,
        participation_score=90,
        math_score=93,
        science_score=90,
        english_score=88,
        computing_score=95,
    )
    res = predict_student(student, bundle=model_bundle)
    assert 80.0 <= res["predicted_score"] <= 100.0
    assert res["performance_category"] in ("Excellent", "Good")
    assert res["risk_level"] == "Low Risk"


# TC02: Normal at-risk student detection
def test_tc02_normal_at_risk_student(model_bundle):
    student = make_valid_student(
        attendance_pct=52,
        previous_marks=38,
        assignment_score=42,
        study_hours_per_week=4,
        participation_score=35,
        math_score=36,
        science_score=41,
        english_score=48,
        computing_score=40,
    )
    res = predict_student(student, bundle=model_bundle)
    assert res["predicted_score"] < 55.0
    assert res["risk_level"] == "High Risk"
    assert len(res["recommendations"]) >= 3


# TC03: Missing required field in single student input
def test_tc03_missing_field_validation():
    student = make_valid_student()
    del student["attendance_pct"]
    is_valid, errors, _ = validate_student_input(student)
    assert not is_valid
    assert any("attendance_pct" in err for err in errors)


# TC04: Empty string / None field validation
def test_tc04_none_value_validation():
    student = make_valid_student(math_score=None)
    is_valid, errors, _ = validate_student_input(student)
    assert not is_valid
    assert any("math_score" in err for err in errors)


# TC05: Invalid negative / out-of-range input
def test_tc05_negative_and_over_max_input():
    student = make_valid_student(attendance_pct=-5, study_hours_per_week=80)
    is_valid, errors, _ = validate_student_input(student)
    assert not is_valid
    assert len(errors) == 2


# TC06: Non-numeric string & NaN input rejection
def test_tc06_non_numeric_and_nan_input():
    student = make_valid_student(previous_marks="abc", science_score=float("nan"))
    is_valid, errors, _ = validate_student_input(student)
    assert not is_valid
    assert len(errors) == 2


# TC07: Extreme minimum boundary values (all zeros)
def test_tc07_extreme_minimum_zero_boundary(model_bundle):
    student = {col: 0.0 for col in FEATURE_COLUMNS}
    res = predict_student(student, bundle=model_bundle)
    assert 0.0 <= res["predicted_score"] <= 100.0
    assert res["performance_category"] == "Needs Improvement"
    assert res["risk_level"] == "High Risk"


# TC08: Extreme maximum boundary values (100s & 60 hrs)
def test_tc08_extreme_maximum_boundary(model_bundle):
    student = {col: 100.0 for col in FEATURE_COLUMNS}
    student["study_hours_per_week"] = 60.0
    res = predict_student(student, bundle=model_bundle)
    assert 85.0 <= res["predicted_score"] <= 100.0
    assert res["performance_category"] == "Excellent"
    assert res["risk_level"] == "Low Risk"


# TC09: Edge case — High marks but critically low attendance
def test_tc09_edge_high_marks_low_attendance():
    student = make_valid_student(attendance_pct=50.0, previous_marks=88.0)
    risk = assess_risk(predicted_score=76.0, student_data=student)
    assert risk["risk_level"] == "High Risk"
    assert any("attendance" in r.lower() for r in risk["reasons"])


# TC10: Category threshold boundaries
def test_tc10_category_boundaries():
    assert classify_performance(85.0) == "Excellent"
    assert classify_performance(70.0) == "Good"
    assert classify_performance(50.0) == "Average"
    assert classify_performance(49.9) == "Needs Improvement"


# TC11: Batch CSV cleaning with missing values & duplicate IDs
def test_tc11_batch_cleaning_missing_and_duplicates(model_bundle):
    csv_text = (
        "student_id,attendance_pct,previous_marks,assignment_score,study_hours_per_week,"
        "participation_score,math_score,science_score,english_score,computing_score\n"
        "S1,80,75,78,12,70,72,74,76,80\n"
        "S1,80,75,78,12,70,72,74,76,80\n"
        "S2,,60,65,10,60,58,62,64,66\n"
    )
    raw_df = load_dataset(io.StringIO(csv_text), filename="batch.csv")
    pred_df, report = predict_batch(raw_df, bundle=model_bundle)
    assert report["duplicates_removed"] == 1
    assert report["missing_values_filled"] == 1
    assert len(pred_df) == 2
    assert "predicted_score" in pred_df.columns
    assert "risk_level" in pred_df.columns


# TC12: Batch upload missing required column raises clear error
def test_tc12_batch_missing_required_column():
    bad_df = pd.DataFrame({"student_id": ["S1"], "attendance_pct": [85]})
    with pytest.raises(ValueError, match="Missing required column"):
        clean_dataset(bad_df)

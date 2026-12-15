"""
Data processing, input validation, classification, risk analysis,
and personalized study recommendation helpers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


FEATURE_COLUMNS: List[str] = [
    "attendance_pct",
    "previous_marks",
    "assignment_score",
    "study_hours_per_week",
    "participation_score",
    "math_score",
    "science_score",
    "english_score",
    "computing_score",
]

SUBJECT_COLUMNS: List[str] = [
    "math_score",
    "science_score",
    "english_score",
    "computing_score",
]

SUBJECT_LABELS: Dict[str, str] = {
    "math_score": "Mathematics",
    "science_score": "Science",
    "english_score": "English",
    "computing_score": "Computing",
}

FEATURE_RANGES: Dict[str, Tuple[float, float, str]] = {
    "attendance_pct": (0.0, 100.0, "Attendance (%)"),
    "previous_marks": (0.0, 100.0, "Previous Exam Marks"),
    "assignment_score": (0.0, 100.0, "Assignment Score"),
    "study_hours_per_week": (0.0, 60.0, "Study Hours per Week"),
    "participation_score": (0.0, 100.0, "Participation Score"),
    "math_score": (0.0, 100.0, "Mathematics Score"),
    "science_score": (0.0, 100.0, "Science Score"),
    "english_score": (0.0, 100.0, "English Score"),
    "computing_score": (0.0, 100.0, "Computing Score"),
}

TARGET_COLUMN = "final_score"


def load_dataset(file_source: Any, filename: str | None = None) -> pd.DataFrame:
    """Load a CSV or JSON dataset from a file path or file-like object."""
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path)
        elif suffix == ".json":
            df = pd.read_json(path)
        else:
            raise ValueError("Unsupported file format. Please upload a .csv or .json file.")
    else:
        name = (filename or getattr(file_source, "name", "")).lower()
        if name.endswith(".json"):
            raw = file_source.read()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            parsed = json.loads(raw)
            df = pd.DataFrame(parsed)
        elif name.endswith(".csv") or name == "":
            df = pd.read_csv(file_source)
        else:
            raise ValueError("Unsupported file format. Please upload a .csv or .json file.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    df.columns = [str(col).strip() for col in df.columns]
    return df


def clean_dataset(df: pd.DataFrame, require_target: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate required columns, coerce numeric types, clip out-of-range values
    or raise errors on unusable columns, and impute missing values with column medians.
    """
    if df is None or df.empty:
        raise ValueError("Dataset contains no rows.")

    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    required = list(FEATURE_COLUMNS) + ([TARGET_COLUMN] if require_target else [])
    missing_cols = [col for col in required if col not in cleaned.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(required)}"
        )

    if "student_id" not in cleaned.columns:
        cleaned.insert(0, "student_id", [f"STU{i:03d}" for i in range(1, len(cleaned) + 1)])
    else:
        cleaned["student_id"] = cleaned["student_id"].fillna("").astype(str).str.strip()
        empty_mask = cleaned["student_id"] == ""
        if empty_mask.any():
            cleaned.loc[empty_mask, "student_id"] = [
                f"ROW{i:03d}" for i in range(1, int(empty_mask.sum()) + 1)
            ]

    duplicates_removed = int(cleaned.duplicated(subset=["student_id"]).sum())
    if duplicates_removed > 0:
        cleaned = cleaned.drop_duplicates(subset=["student_id"], keep="first").reset_index(drop=True)

    missing_values_filled = 0
    out_of_range_clipped = 0

    for col in required:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned[col].isna().all():
            raise ValueError(f"Column '{col}' contains no valid numeric values.")

        na_count = int(cleaned[col].isna().sum())
        if na_count > 0:
            median_val = float(cleaned[col].median())
            cleaned[col] = cleaned[col].fillna(median_val)
            missing_values_filled += na_count

        min_val, max_val, _ = FEATURE_RANGES.get(col, (0.0, 100.0, col))
        oor_count = int(((cleaned[col] < min_val) | (cleaned[col] > max_val)).sum())
        if oor_count > 0:
            cleaned[col] = cleaned[col].clip(lower=min_val, upper=max_val)
            out_of_range_clipped += oor_count

    report = {
        "rows": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "missing_values_filled": missing_values_filled,
        "out_of_range_clipped": out_of_range_clipped,
    }
    return cleaned, report


def validate_student_input(student_data: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, float]]:
    """
    Validate a single student's input dictionary.
    Returns (is_valid, error_messages, sanitized_numeric_dict).
    """
    errors: List[str] = []
    sanitized: Dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        min_val, max_val, label = FEATURE_RANGES[col]
        if col not in student_data or student_data[col] is None or student_data[col] == "":
            errors.append(f"{label} ({col}) is required.")
            continue

        raw_val = student_data[col]
        if isinstance(raw_val, bool):
            errors.append(f"{label} ({col}) must be a number, not a boolean.")
            continue

        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"{label} ({col}) must be a valid number.")
            continue

        if math.isnan(num_val) or math.isinf(num_val):
            errors.append(f"{label} ({col}) cannot be NaN or infinite.")
            continue

        if num_val < min_val or num_val > max_val:
            errors.append(f"{label} ({col}) must be between {min_val:g} and {max_val:g}.")
            continue

        sanitized[col] = round(num_val, 2)

    return len(errors) == 0, errors, sanitized


def classify_performance(predicted_score: float) -> str:
    """Map predicted numerical score (0–100) to a performance category."""
    score = float(np.clip(predicted_score, 0.0, 100.0))
    if score >= 85.0:
        return "Excellent"
    if score >= 70.0:
        return "Good"
    if score >= 50.0:
        return "Average"
    return "Needs Improvement"


def assess_risk(predicted_score: float, student_data: Dict[str, float]) -> Dict[str, Any]:
    """
    Determine academic risk level ('Low Risk', 'Medium Risk', 'High Risk')
    and explain the specific triggers behind that classification.
    """
    reasons: List[str] = []
    attendance = float(student_data.get("attendance_pct", 0.0))
    assignments = float(student_data.get("assignment_score", 0.0))
    study_hours = float(student_data.get("study_hours_per_week", 0.0))
    previous_marks = float(student_data.get("previous_marks", 0.0))

    weak_subjects = [
        SUBJECT_LABELS[col]
        for col in SUBJECT_COLUMNS
        if float(student_data.get(col, 0.0)) < 50.0
    ]

    if predicted_score < 50.0:
        reasons.append(f"Forecasted score ({predicted_score:.1f}) is below the 50% passing threshold.")
    elif predicted_score < 65.0:
        reasons.append(f"Forecasted score ({predicted_score:.1f}) is in the borderline range (< 65%).")

    if attendance < 65.0:
        reasons.append(f"Critically low attendance ({attendance:.1f}% < 65%).")
    elif attendance < 75.0:
        reasons.append(f"Attendance ({attendance:.1f}%) is below the recommended 75% benchmark.")

    if assignments < 55.0:
        reasons.append(f"Low assignment completion/score ({assignments:.1f}%).")

    if study_hours < 8.0:
        reasons.append(f"Low weekly study time ({study_hours:.1f} hrs/week < 8 hrs).")

    if previous_marks < 50.0:
        reasons.append(f"Low previous exam foundation ({previous_marks:.1f}%).")

    if weak_subjects:
        reasons.append(f"Subject(s) below 50%: {', '.join(weak_subjects)}.")

    # Determine overall risk tier
    if (
        predicted_score < 50.0
        or attendance < 60.0
        or (predicted_score < 60.0 and (attendance < 75.0 or assignments < 55.0))
        or len(weak_subjects) >= 3
    ):
        level = "High Risk"
        color = "#DC2626"
    elif (
        predicted_score < 68.0
        or attendance < 75.0
        or assignments < 60.0
        or study_hours < 8.0
        or len(weak_subjects) >= 1
    ):
        level = "Medium Risk"
        color = "#D97706"
    else:
        level = "Low Risk"
        color = "#16A34A"
        if not reasons:
            reasons.append("All core academic indicators are on track.")

    return {
        "risk_level": level,
        "color": color,
        "reasons": reasons,
        "weak_subjects": weak_subjects,
    }


def generate_recommendations(
    student_data: Dict[str, float],
    predicted_score: float,
    risk_info: Dict[str, Any],
) -> List[str]:
    """Generate actionable, prioritized study recommendations for the student."""
    recs: List[str] = []

    attendance = float(student_data.get("attendance_pct", 0.0))
    assignments = float(student_data.get("assignment_score", 0.0))
    study_hours = float(student_data.get("study_hours_per_week", 0.0))
    participation = float(student_data.get("participation_score", 0.0))
    previous_marks = float(student_data.get("previous_marks", 0.0))

    if attendance < 75.0:
        recs.append(
            f"Raise attendance from {attendance:.1f}% to at least 80% by attending core lectures "
            "and reviewing missed class notes within 24 hours."
        )

    if assignments < 70.0:
        recs.append(
            f"Improve assignment score ({assignments:.1f}%) by starting coursework early, "
            "following grading rubrics, and submitting all practice tasks on time."
        )

    if study_hours < 12.0:
        target_hours = max(12.0, round(study_hours + 5.0, 1))
        recs.append(
            f"Increase structured weekly study time from {study_hours:.1f} hrs to ~{target_hours:.0f} hrs "
            "using focused 45-minute study blocks (Pomodoro method)."
        )

    if participation < 60.0:
        recs.append(
            "Boost class participation by asking at least one clarifying question per session "
            "and joining peer study groups or lab discussions."
        )

    # Identify weakest subject(s)
    subject_scores = {col: float(student_data.get(col, 0.0)) for col in SUBJECT_COLUMNS}
    sorted_subjects = sorted(subject_scores.items(), key=lambda item: item[1])
    weakest_col, weakest_val = sorted_subjects[0]
    weakest_name = SUBJECT_LABELS[weakest_col]

    if weakest_val < 70.0:
        recs.append(
            f"Prioritize {weakest_name} (currently {weakest_val:.1f}%): dedicate 2 extra weekly "
            "practice sessions to past exam problems and core concept summaries."
        )

    if previous_marks < 60.0:
        recs.append(
            "Schedule weekly mock quizzes on foundational topics from earlier units to close "
            "prerequisite gaps before upcoming exams."
        )

    if predicted_score >= 85.0 and risk_info["risk_level"] == "Low Risk":
        recs.append(
            "Maintain current study consistency and consider advanced challenge problems or "
            "peer mentoring to reinforce mastery."
        )

    if not recs:
        recs.append(
            "Keep a balanced weekly revision timetable and practice timed mock papers to "
            "convert steady performance into top-tier scores."
        )

    return recs

"""
Inference, Prediction Explanation, Batch Forecasting, and Optional Groq AI Coach.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from utils.data_processing import (
    FEATURE_COLUMNS,
    FEATURE_RANGES,
    assess_risk,
    classify_performance,
    clean_dataset,
    generate_recommendations,
    validate_student_input,
)


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "model.pkl"
DEFAULT_DATA_PATH = BASE_DIR / "data" / "dataset.csv"


def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Load the serialized model bundle, training automatically if not yet created."""
    if not model_path.exists():
        if not DEFAULT_DATA_PATH.exists():
            from generate_data import main as generate_data_main

            generate_data_main()
        from train_model import train_and_save

        return train_and_save(data_path=DEFAULT_DATA_PATH, model_path=model_path)

    with open(model_path, "rb") as f:
        return pickle.load(f)


def explain_prediction(
    student_data: Dict[str, float],
    bundle: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Explain why the student received their forecasted score by comparing each input
    against the dataset average weighted by the model's feature importances.
    """
    importances: Dict[str, float] = bundle.get("feature_importances", {})
    means: Dict[str, float] = bundle.get("dataset_stats", {}).get("feature_means", {})

    factors: List[Dict[str, Any]] = []
    for col in FEATURE_COLUMNS:
        _, max_val, label = FEATURE_RANGES[col]
        student_val = float(student_data[col])
        avg_val = float(means.get(col, student_val))
        weight = float(importances.get(col, 1.0 / len(FEATURE_COLUMNS)))
        # Normalized difference relative to feature scale
        normalized_delta = (student_val - avg_val) / max(max_val, 1.0)
        weighted_impact = normalized_delta * weight * 100.0

        factors.append(
            {
                "feature": col,
                "label": label,
                "student_value": round(student_val, 1),
                "class_average": round(avg_val, 1),
                "importance_pct": round(weight * 100.0, 1),
                "relative_impact": round(weighted_impact, 2),
                "direction": "Positive" if weighted_impact >= 0 else "Needs Attention",
            }
        )

    factors_sorted = sorted(factors, key=lambda item: abs(item["relative_impact"]), reverse=True)
    strengths = [f for f in factors_sorted if f["relative_impact"] >= 0][:3]
    weaknesses = [f for f in factors_sorted if f["relative_impact"] < 0][:3]

    return {
        "all_factors": factors_sorted,
        "top_strengths": strengths,
        "top_weaknesses": weaknesses,
    }


def predict_student(
    student_data: Dict[str, Any],
    bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate inputs, predict final score, classify category/risk, and explain results."""
    is_valid, errors, sanitized = validate_student_input(student_data)
    if not is_valid:
        raise ValueError("Invalid student input: " + " | ".join(errors))

    loaded_bundle = bundle or load_model_bundle()
    model = loaded_bundle["model"]

    input_df = pd.DataFrame([[sanitized[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    raw_pred = float(model.predict(input_df)[0])
    predicted_score = round(float(np.clip(raw_pred, 0.0, 100.0)), 1)

    category = classify_performance(predicted_score)
    risk_info = assess_risk(predicted_score, sanitized)
    recommendations = generate_recommendations(sanitized, predicted_score, risk_info)
    explanation = explain_prediction(sanitized, loaded_bundle)

    return {
        "predicted_score": predicted_score,
        "performance_category": category,
        "risk_level": risk_info["risk_level"],
        "risk_color": risk_info["color"],
        "risk_reasons": risk_info["reasons"],
        "weak_subjects": risk_info["weak_subjects"],
        "recommendations": recommendations,
        "explanation": explanation,
        "model_name": loaded_bundle.get("best_model_name", "Trained Regressor"),
        "sanitized_input": sanitized,
    }


def predict_batch(
    df: pd.DataFrame,
    bundle: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run validated batch predictions on an uploaded student dataset."""
    cleaned_df, clean_report = clean_dataset(df, require_target=False)
    loaded_bundle = bundle or load_model_bundle()
    model = loaded_bundle["model"]

    raw_preds = model.predict(cleaned_df[FEATURE_COLUMNS])
    scores = np.clip(raw_preds, 0.0, 100.0).round(1)

    categories: List[str] = []
    risk_levels: List[str] = []
    primary_actions: List[str] = []

    for idx, row in cleaned_df.iterrows():
        pred_val = float(scores[idx])
        row_dict = {col: float(row[col]) for col in FEATURE_COLUMNS}
        cat = classify_performance(pred_val)
        risk = assess_risk(pred_val, row_dict)
        recs = generate_recommendations(row_dict, pred_val, risk)

        categories.append(cat)
        risk_levels.append(risk["risk_level"])
        primary_actions.append(recs[0] if recs else "")

    result_df = cleaned_df.copy()
    result_df["predicted_score"] = scores
    result_df["performance_category"] = categories
    result_df["risk_level"] = risk_levels
    result_df["primary_recommendation"] = primary_actions

    return result_df, clean_report


def get_groq_ai_advice(
    student_data: Dict[str, float],
    prediction_result: Dict[str, Any],
    api_key: Optional[str] = None,
) -> Tuple[Optional[str], str]:
    """
    Generate personalized study coaching via Groq API using ONLY anonymized metrics.
    Returns (advice_text_or_None, status_message).
    """
    resolved_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not resolved_key or resolved_key == "your_groq_api_key_here":
        return None, "Groq API key not configured. Using built-in rule-based recommendations."

    try:
        from groq import Groq

        client = Groq(api_key=resolved_key)
        model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

        # Privacy-first prompt: never include student names, emails, or real IDs.
        prompt = (
            "You are an academic mentor. Based ONLY on these anonymized student metrics, "
            "provide a concise 4-bullet study improvement plan (under 140 words):\n"
            f"- Attendance: {student_data['attendance_pct']}%\n"
            f"- Previous Exam Marks: {student_data['previous_marks']}\n"
            f"- Assignment Score: {student_data['assignment_score']}\n"
            f"- Study Hours/Week: {student_data['study_hours_per_week']}\n"
            f"- Class Participation: {student_data['participation_score']}\n"
            f"- Subject Scores -> Math: {student_data['math_score']}, Science: {student_data['science_score']}, "
            f"English: {student_data['english_score']}, Computing: {student_data['computing_score']}\n"
            f"- Forecasted Score: {prediction_result['predicted_score']} ({prediction_result['performance_category']}, {prediction_result['risk_level']})\n"
        )

        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "Give practical, encouraging, student-friendly academic advice."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            max_tokens=220,
        )
        content = response.choices[0].message.content
        return content.strip() if content else None, "Generated via Groq AI (anonymized metrics only)."
    except Exception as exc:
        return None, f"Groq API unavailable ({type(exc).__name__}). Showing built-in recommendations."

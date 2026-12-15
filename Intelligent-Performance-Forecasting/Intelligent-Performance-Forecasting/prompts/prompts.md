# Prompt Engineering Log

This file documents the key prompts used during planning, development, and AI recommendation generation.

## 1. System Design Prompt
- Goal: Design a beginner-friendly, modular Python + Streamlit AI mini-project (`Intelligent Performance Forecasting & Decision Support System`) using Pandas, NumPy, Scikit-learn, Plotly, and optional Groq API integration.
- Constraints: Synthetic data only (~100 records), real train/test evaluation metrics (MAE, RMSE, R²), strict input validation, zero hardcoded secrets, and Responsible AI disclosures.

## 2. Optional Groq AI Academic Mentor Prompt (Anonymized)
Used inside `model.py -> get_groq_ai_advice()` **only** when the user provides a `GROQ_API_KEY`:

```text
System: Give practical, encouraging, student-friendly academic advice.

User:
You are an academic mentor. Based ONLY on these anonymized student metrics,
provide a concise 4-bullet study improvement plan (under 140 words):
- Attendance: {attendance_pct}%
- Previous Exam Marks: {previous_marks}
- Assignment Score: {assignment_score}
- Study Hours/Week: {study_hours_per_week}
- Class Participation: {participation_score}
- Subject Scores -> Math: {math_score}, Science: {science_score}, English: {english_score}, Computing: {computing_score}
- Forecasted Score: {predicted_score} ({performance_category}, {risk_level})
```

> **Privacy Design Note**: Student IDs, names, or any personally identifiable information (PII) are never included in external LLM prompts.

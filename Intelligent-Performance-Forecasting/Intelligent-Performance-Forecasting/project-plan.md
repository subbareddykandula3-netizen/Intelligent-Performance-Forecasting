# Project Plan: Intelligent Performance Forecasting & Decision Support System

## 1. Problem Statement
Educational institutions and students often notice academic decline only after final examinations, when it is too late for timely intervention. Manually tracking attendance, assignments, study habits, and subject-wise marks across dozens or hundreds of students is time-consuming and prone to oversight. There is a need for an accessible, data-driven decision support tool that forecasts upcoming student performance early, flags at-risk learners, and suggests personalized study actions.

## 2. Objectives
1. Analyze multi-factor student academic indicators (attendance, prior marks, assignments, study hours, participation, and subject scores).
2. Train and compare supervised Machine Learning regression models (Linear Regression, Decision Tree Regressor, Random Forest Regressor) using MAE, RMSE, and R² metrics.
3. Classify predicted scores into clear performance tiers and identify At-Risk students early.
4. Provide interactive visualizations (subject-wise charts, attendance vs. marks analysis, prediction gauges, and score explanation).
5. Deliver personalized, actionable study recommendations (rule-based engine with optional Groq AI enhancement).
6. Support both individual student forecasting and batch dataset upload (CSV/JSON) with input validation and privacy safeguards.

## 3. Scope
- **In Scope**:
  - Synthetic student dataset (~100 records) for safe academic demonstration.
  - Regression-based score forecasting (`0–100`) and rule-assisted risk/category classification.
  - Interactive Streamlit web interface with single-student prediction, batch CSV/JSON analysis, model evaluation view, and prediction history comparison.
  - Local execution in VS Code, unit testing, ZIP packaging, GitHub hosting, and Streamlit Community Cloud deployment.
- **Out of Scope**:
  - Integration with live school ERP/LMS databases.
  - Real student PII storage or automated high-stakes grading decisions without educator review.

## 4. System Modules
1. **Data Generation Module (`generate_data.py`)**: Generates a reproducible synthetic dataset (`data/dataset.csv`) with 100 student records.
2. **Data Processing & Validation Module (`utils/data_processing.py`)**: Handles CSV/JSON loading, schema validation, range checks, missing-value cleaning, categorization, risk assessment, and personalized recommendations.
3. **Model Training & Evaluation Module (`train_model.py`)**: Splits data (80/20), trains Linear Regression, Decision Tree, and Random Forest models, computes MAE/RMSE/R², selects the best model, and saves `models/model.pkl` and `models/metrics.json`.
4. **Inference & Decision Support Module (`model.py`)**: Loads the saved model artifact, predicts scores, computes feature-level explanations, and optionally calls the Groq API for tailored study coaching.
5. **Web Frontend (`app.py`)**: Streamlit dashboard with forms, file uploader, Plotly visualizations, prediction history, model metrics, and Responsible AI notices.

## 5. System Workflow
```
[Synthetic / Uploaded Data]
          │
          ▼
[Validation & Cleaning] ──(Invalid)──▶ [User-Friendly Error Message]
          │ (Valid)
          ▼
[ML Model Inference (model.pkl)]
          │
          ├──▶ Predicted Score (0–100)
          ├──▶ Performance Category (Excellent / Good / Average / Needs Improvement)
          ├──▶ Risk Level (Low / Medium / High)
          ├──▶ Explanation (Top Factors & Benchmarks)
          └──▶ Personalized Recommendations (Rule-Based + Optional Groq AI)
```

## 6. Expected Output
- Predicted final academic score (`0–100`) with comparison against dataset averages.
- Clear category badge and At-Risk flag with reasons.
- Interactive Plotly charts (subject-wise breakdown, attendance vs. marks trend, feature impact).
- Actionable study plan tailored to weak subjects, low attendance, or low study hours.
- Downloadable batch prediction CSV when uploading a class dataset.

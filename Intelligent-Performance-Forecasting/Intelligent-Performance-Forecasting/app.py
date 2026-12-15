"""
Streamlit Frontend for the Intelligent Performance Forecasting & Decision Support System.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import get_groq_ai_advice, load_model_bundle, predict_batch, predict_student
from utils.data_processing import (
    FEATURE_COLUMNS,
    SUBJECT_COLUMNS,
    SUBJECT_LABELS,
    load_dataset,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"

SAMPLE_PROFILES: Dict[str, Dict[str, float]] = {
    "Custom / Default": {
        "attendance_pct": 82.0,
        "previous_marks": 74.0,
        "assignment_score": 78.0,
        "study_hours_per_week": 14.0,
        "participation_score": 72.0,
        "math_score": 71.0,
        "science_score": 75.0,
        "english_score": 76.0,
        "computing_score": 80.0,
    },
    "High Performer": {
        "attendance_pct": 95.0,
        "previous_marks": 90.0,
        "assignment_score": 92.0,
        "study_hours_per_week": 24.0,
        "participation_score": 88.0,
        "math_score": 91.0,
        "science_score": 89.0,
        "english_score": 86.0,
        "computing_score": 94.0,
    },
    "At-Risk Student": {
        "attendance_pct": 54.0,
        "previous_marks": 42.0,
        "assignment_score": 45.0,
        "study_hours_per_week": 5.0,
        "participation_score": 38.0,
        "math_score": 40.0,
        "science_score": 44.0,
        "english_score": 52.0,
        "computing_score": 46.0,
    },
}


st.set_page_config(
    page_title="Intelligent Performance Forecasting System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean, readable card and typography styling."""
    st.markdown(
        """
        <style>
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 18px 20px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        }
        .metric-label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #475569;
            margin-bottom: 6px;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .metric-value {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .rec-box {
            background-color: #F8FAFC;
            border-left: 4px solid #2563EB;
            padding: 10px 14px;
            border-radius: 6px;
            margin-bottom: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_secret_groq_key() -> str:
    """Safely check Streamlit secrets or environment variables for GROQ_API_KEY."""
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        return secret_key
    except Exception:
        return ""


@st.cache_resource
def cached_model_bundle() -> Dict[str, Any]:
    """Load the trained model artifact once per app session."""
    return load_model_bundle()


@st.cache_data
def cached_reference_dataset() -> pd.DataFrame:
    """Load the baseline synthetic dataset for benchmarks and exploration."""
    if not DATA_PATH.exists():
        from generate_data import main as generate_data_main

        generate_data_main()
    return load_dataset(DATA_PATH)


def build_score_gauge(score: float) -> go.Figure:
    """Create a Plotly gauge indicator for the predicted final score."""
    bar_color = "#16A34A" if score >= 70 else ("#D97706" if score >= 50 else "#DC2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 28}},
            title={"text": "Forecasted Final Score", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 50], "color": "#FEE2E2"},
                    {"range": [50, 70], "color": "#FEF3C7"},
                    {"range": [70, 85], "color": "#DBEAFE"},
                    {"range": [85, 100], "color": "#DCFCE7"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def build_subject_chart(student_input: Dict[str, float], class_means: Dict[str, float]) -> go.Figure:
    """Compare student subject scores against dataset averages."""
    rows = []
    for col in SUBJECT_COLUMNS:
        label = SUBJECT_LABELS[col]
        rows.append({"Subject": label, "Score": student_input[col], "Group": "Student"})
        rows.append({"Subject": label, "Score": class_means.get(col, 70.0), "Group": "Class Average"})

    chart_df = pd.DataFrame(rows)
    fig = px.bar(
        chart_df,
        x="Subject",
        y="Score",
        color="Group",
        barmode="group",
        color_discrete_map={"Student": "#2563EB", "Class Average": "#94A3B8"},
        title="Subject-Wise Performance vs. Class Average",
    )
    fig.update_layout(yaxis_range=[0, 105], height=330, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_factor_chart(explanation: Dict[str, Any]) -> go.Figure:
    """Visualize feature-level relative contributions to the forecast."""
    factors_df = pd.DataFrame(explanation["all_factors"])
    factors_df = factors_df.sort_values("relative_impact", ascending=True)
    fig = px.bar(
        factors_df,
        x="relative_impact",
        y="label",
        orientation="h",
        color="direction",
        color_discrete_map={"Positive": "#16A34A", "Needs Attention": "#DC2626"},
        title="Key Factors Explaining This Forecast (vs. Class Average)",
        labels={"relative_impact": "Weighted Impact Index", "label": "Academic Indicator"},
    )
    fig.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def main() -> None:
    """Render the Streamlit dashboard."""
    inject_custom_css()

    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    bundle = cached_model_bundle()
    ref_df = cached_reference_dataset()
    class_means = bundle.get("dataset_stats", {}).get("feature_means", {})

    # Header
    st.title("🎓 Intelligent Performance Forecasting & Decision Support System")
    st.caption(
        "AI-powered academic forecasting, early at-risk detection, and personalized study support "
        "| Built with Python, Scikit-learn, Plotly & Streamlit"
    )
    st.info(
        "**Synthetic Data Notice:** This prototype uses a synthetic dataset of 100 generated student "
        "records for educational demonstration. Predictions support—never replace—educator judgment.",
        icon="ℹ️",
    )

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Configuration")
        selected_profile = st.selectbox(
            "Load Sample Student Profile",
            list(SAMPLE_PROFILES.keys()),
            help="Quickly populate the prediction form with realistic test profiles.",
        )
        use_groq = st.checkbox(
            "Enable Groq AI Study Mentor (Optional)",
            value=False,
            help="Requires GROQ_API_KEY in .env or Streamlit Secrets. Sends only anonymized metrics.",
        )
        st.divider()
        st.subheader("Active ML Model")
        best_name = bundle.get("best_model_name", "Unknown")
        best_metrics = next(
            (m for m in bundle.get("metrics", []) if m["model_name"] == best_name),
            {},
        )
        st.write(f"**Model:** {best_name}")
        if best_metrics:
            st.write(f"**Test R²:** `{best_metrics['r2']:.4f}`")
            st.write(f"**Test RMSE:** `{best_metrics['rmse']:.4f}`")
            st.write(f"**Test MAE:** `{best_metrics['mae']:.4f}`")

    tab_predict, tab_batch, tab_eval, tab_history = st.tabs(
        [
            "🎯 Single Student Forecast",
            "📂 Batch Dataset Upload",
            "📊 Model & Class Analytics",
            "🕒 History & Responsible AI",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: SINGLE STUDENT FORECAST
    # ------------------------------------------------------------------
    with tab_predict:
        defaults = SAMPLE_PROFILES[selected_profile]
        with st.form("student_prediction_form"):
            st.subheader("Enter Student Academic Indicators")
            col1, col2, col3 = st.columns(3)

            with col1:
                student_label = st.text_input("Student ID / Label (Optional)", value="STU_DEMO")
                attendance_pct = st.number_input(
                    "Attendance (%)", min_value=0.0, max_value=100.0,
                    value=float(defaults["attendance_pct"]), step=1.0,
                )
                previous_marks = st.number_input(
                    "Previous Exam Marks (0–100)", min_value=0.0, max_value=100.0,
                    value=float(defaults["previous_marks"]), step=1.0,
                )

            with col2:
                assignment_score = st.number_input(
                    "Assignment Score (0–100)", min_value=0.0, max_value=100.0,
                    value=float(defaults["assignment_score"]), step=1.0,
                )
                study_hours_per_week = st.number_input(
                    "Study Hours / Week (0–60)", min_value=0.0, max_value=60.0,
                    value=float(defaults["study_hours_per_week"]), step=0.5,
                )
                participation_score = st.number_input(
                    "Class Participation (0–100)", min_value=0.0, max_value=100.0,
                    value=float(defaults["participation_score"]), step=1.0,
                )

            with col3:
                math_score = st.number_input(
                    "Mathematics Score (0–100)", min_value=0.0, max_value=100.0,
                    value=float(defaults["math_score"]), step=1.0,
                )
                science_score = st.number_input(
                    "Science Score (0–100)", min_value=0.0, max_value=100.0,
                    value=float(defaults["science_score"]), step=1.0,
                )
                english_score = st.number_input(
                    "English Score (0–100)", min_value=0.0, max_value=100.0,
                    value=float(defaults["english_score"]), step=1.0,
                )
                computing_score = st.number_input(
                    "Computing Score (0–100)", min_value=0.0, max_value=100.0,
                    value=float(defaults["computing_score"]), step=1.0,
                )

            submitted = st.form_submit_button("🔮 Predict Performance", type="primary", use_container_width=True)

        if submitted:
            payload = {
                "attendance_pct": attendance_pct,
                "previous_marks": previous_marks,
                "assignment_score": assignment_score,
                "study_hours_per_week": study_hours_per_week,
                "participation_score": participation_score,
                "math_score": math_score,
                "science_score": science_score,
                "english_score": english_score,
                "computing_score": computing_score,
            }
            try:
                result = predict_student(payload, bundle=bundle)
                st.session_state["last_prediction"] = {
                    "student_label": student_label.strip() or "STU_DEMO",
                    "payload": payload,
                    "result": result,
                }
                st.session_state["prediction_history"].append(
                    {
                        "Timestamp": datetime.now().strftime("%H:%M:%S"),
                        "Student": student_label.strip() or "STU_DEMO",
                        "Attendance (%)": attendance_pct,
                        "Prev Marks": previous_marks,
                        "Study Hrs": study_hours_per_week,
                        "Predicted Score": result["predicted_score"],
                        "Category": result["performance_category"],
                        "Risk Level": result["risk_level"],
                    }
                )
            except ValueError as err:
                st.error(f"Validation Error: {err}")

        if "last_prediction" in st.session_state:
            saved = st.session_state["last_prediction"]
            res = saved["result"]
            inp = saved["payload"]

            st.divider()
            st.subheader(f"Forecast Results for `{saved['student_label']}`")

            kpi1, kpi2, kpi3 = st.columns(3)
            with kpi1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Predicted Final Score</div>
                        <div class="metric-value">{res['predicted_score']:.1f} / 100</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with kpi2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Performance Category</div>
                        <div class="metric-value">{res['performance_category']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with kpi3:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Academic Risk Level</div>
                        <div class="metric-value" style="color: {res['risk_color']};">
                            {res['risk_level']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            c_left, c_right = st.columns([1, 1.4])
            with c_left:
                st.plotly_chart(build_score_gauge(res["predicted_score"]), use_container_width=True)
            with c_right:
                st.plotly_chart(build_subject_chart(inp, class_means), use_container_width=True)

            exp_col1, exp_col2 = st.columns([1.2, 1])
            with exp_col1:
                st.plotly_chart(build_factor_chart(res["explanation"]), use_container_width=True)
            with exp_col2:
                st.markdown("#### 🔍 Why This Result?")
                for reason in res["risk_reasons"]:
                    st.write(f"- {reason}")

                strengths = res["explanation"]["top_strengths"]
                weaknesses = res["explanation"]["top_weaknesses"]
                if strengths:
                    st.write("**Top Strengths:** " + ", ".join(s["label"] for s in strengths))
                if weaknesses:
                    st.write("**Areas Pulling Score Down:** " + ", ".join(w["label"] for w in weaknesses))

            st.markdown("#### 💡 Personalized Study Recommendations")
            for rec in res["recommendations"]:
                st.markdown(f'<div class="rec-box">{rec}</div>', unsafe_allow_html=True)

            if use_groq:
                advice, status_msg = get_groq_ai_advice(
                    res["sanitized_input"], res, api_key=get_secret_groq_key()
                )
                if advice:
                    st.success(status_msg)
                    st.markdown(advice)
                else:
                    st.warning(status_msg)

    # ------------------------------------------------------------------
    # TAB 2: BATCH DATASET UPLOAD
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Upload Student Dataset (CSV or JSON)")
        st.write(
            "Upload a `.csv` or `.json` file containing the required academic columns "
            f"(`{', '.join(FEATURE_COLUMNS)}`). Missing numeric values are safely imputed with "
            "column medians, and invalid files show clear error feedback."
        )

        sample_csv = ref_df.head(10).drop(columns=["final_score"]).to_csv(index=False)
        st.download_button(
            "⬇️ Download Sample Input CSV Template",
            data=sample_csv,
            file_name="sample_students_template.csv",
            mime="text/csv",
        )

        uploaded_file = st.file_uploader("Choose a CSV or JSON file", type=["csv", "json"])
        if uploaded_file is not None:
            try:
                uploaded_df = load_dataset(uploaded_file, filename=uploaded_file.name)
                pred_df, report = predict_batch(uploaded_df, bundle=bundle)

                st.success(
                    f"Processed {report['rows']} records | "
                    f"Duplicates removed: {report['duplicates_removed']} | "
                    f"Missing values imputed: {report['missing_values_filled']} | "
                    f"Out-of-range values clipped: {report['out_of_range_clipped']}"
                )

                b1, b2, b3 = st.columns(3)
                b1.metric("Students Analyzed", len(pred_df))
                b2.metric("Average Forecasted Score", f"{pred_df['predicted_score'].mean():.1f}")
                at_risk_count = int((pred_df["risk_level"] == "High Risk").sum())
                b3.metric("High-Risk Students Flagged", at_risk_count)

                st.markdown("#### Dataset Preview & Predictions")
                st.dataframe(pred_df, use_container_width=True)

                ch1, ch2 = st.columns(2)
                with ch1:
                    fig_scatter = px.scatter(
                        pred_df,
                        x="attendance_pct",
                        y="predicted_score",
                        color="risk_level",
                        hover_data=["student_id", "previous_marks", "study_hours_per_week"],
                        color_discrete_map={
                            "Low Risk": "#16A34A",
                            "Medium Risk": "#D97706",
                            "High Risk": "#DC2626",
                        },
                        title="Attendance vs. Predicted Score",
                    )
                    fig_scatter.add_vline(x=75, line_dash="dash", line_color="#64748B")
                    fig_scatter.add_hline(y=50, line_dash="dash", line_color="#DC2626")
                    st.plotly_chart(fig_scatter, use_container_width=True)

                with ch2:
                    risk_counts = pred_df["risk_level"].value_counts().reset_index()
                    risk_counts.columns = ["Risk Level", "Count"]
                    fig_pie = px.pie(
                        risk_counts,
                        names="Risk Level",
                        values="Count",
                        color="Risk Level",
                        color_discrete_map={
                            "Low Risk": "#16A34A",
                            "Medium Risk": "#D97706",
                            "High Risk": "#DC2626",
                        },
                        title="Risk Distribution Across Uploaded Students",
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

                st.download_button(
                    "⬇️ Download Batch Forecast Report (CSV)",
                    data=pred_df.to_csv(index=False),
                    file_name="student_performance_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Could not process uploaded dataset: {exc}")

    # ------------------------------------------------------------------
    # TAB 3: MODEL EVALUATION & CLASS ANALYTICS
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("Machine Learning Model Comparison (80/20 Train-Test Split)")
        metrics_df = pd.DataFrame(bundle["metrics"])
        st.dataframe(
            metrics_df.rename(
                columns={"model_name": "Model", "mae": "MAE", "rmse": "RMSE", "r2": "R² Score"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            fig_r2 = px.bar(
                metrics_df,
                x="model_name",
                y="r2",
                color="model_name",
                title="Model Comparison — R² Score (Higher is Better)",
                labels={"model_name": "Algorithm", "r2": "R² Score"},
            )
            fig_r2.update_layout(showlegend=False, yaxis_range=[0, 1.05])
            st.plotly_chart(fig_r2, use_container_width=True)

        with m_col2:
            imp_items = [
                {"Indicator": k, "Importance (%)": round(v * 100, 1)}
                for k, v in bundle["feature_importances"].items()
            ]
            imp_df = pd.DataFrame(imp_items).sort_values("Importance (%)", ascending=True)
            fig_imp = px.bar(
                imp_df,
                x="Importance (%)",
                y="Indicator",
                orientation="h",
                title=f"Feature Importance ({bundle['best_model_name']})",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        st.divider()
        st.subheader("Synthetic Dataset Exploration (100 Students)")
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            fig_att = px.scatter(
                ref_df,
                x="attendance_pct",
                y="final_score",
                color="study_hours_per_week",
                title="Attendance vs. Final Score (Synthetic Class)",
                labels={"attendance_pct": "Attendance (%)", "final_score": "Final Score"},
            )
            st.plotly_chart(fig_att, use_container_width=True)
        with d_col2:
            fig_hist = px.histogram(
                ref_df,
                x="final_score",
                nbins=15,
                title="Distribution of Final Scores in Synthetic Dataset",
                labels={"final_score": "Final Score"},
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: PREDICTION HISTORY & RESPONSIBLE AI
    # ------------------------------------------------------------------
    with tab_history:
        st.subheader("Session Prediction History & Comparison")
        history = st.session_state.get("prediction_history", [])
        if history:
            hist_df = pd.DataFrame(history)
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

            if len(hist_df) >= 2:
                fig_hist_cmp = px.bar(
                    hist_df,
                    x="Student",
                    y="Predicted Score",
                    color="Risk Level",
                    color_discrete_map={
                        "Low Risk": "#16A34A",
                        "Medium Risk": "#D97706",
                        "High Risk": "#DC2626",
                    },
                    title="Predicted Score Comparison Across Session Forecasts",
                )
                st.plotly_chart(fig_hist_cmp, use_container_width=True)

            if st.button("🗑️ Clear Session History"):
                st.session_state["prediction_history"] = []
                st.rerun()
        else:
            st.info("No predictions made in this session yet. Run a forecast in the first tab to track history.")

        st.divider()
        st.subheader("🛡️ Responsible AI & Privacy Considerations")
        st.markdown(
            """
            1. **Synthetic Data Only**: All 100 baseline records in `data/dataset.csv` are artificially generated for educational prototyping and contain zero real student information.
            2. **Human-in-the-Loop Decision Support**: Model forecasts and risk flags are advisory indicators meant to assist educators and students early—never for automated grading, admission, or disciplinary actions.
            3. **Transparency & Explainability**: Every forecast includes a breakdown of contributing factors (attendance, prior marks, study hours, subject scores) and explicit risk criteria.
            4. **Privacy & Security**: Uploaded files are processed in memory without permanent server storage. If the optional Groq AI mentor is enabled, only anonymized numeric metrics (no names or IDs) are sent, and API keys are loaded strictly from environment variables or Streamlit Secrets.
            """
        )


if __name__ == "__main__":
    main()

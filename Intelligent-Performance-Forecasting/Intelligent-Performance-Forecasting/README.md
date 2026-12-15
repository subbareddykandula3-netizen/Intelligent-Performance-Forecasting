# 🎓 Intelligent Performance Forecasting & Decision Support System

An end-to-end, beginner-friendly AI mini-project built with **Python, Scikit-learn, Pandas, NumPy, Plotly, and Streamlit**. The application analyzes student academic indicators, forecasts final exam performance, flags at-risk students early, explains contributing factors, and provides personalized study recommendations.

---

## 1. Problem Statement
Academic decline is often detected only after final exams, leaving little time for corrective support. Instructors and students need an accessible decision support tool that combines attendance, prior performance, assignments, study habits, and subject scores to forecast outcomes early and recommend targeted actions.

## 2. Objectives
- Forecast final student performance (`0–100`) using supervised Machine Learning.
- Classify students into clear performance tiers (`Excellent`, `Good`, `Average`, `Needs Improvement`).
- Identify at-risk learners (`Low Risk`, `Medium Risk`, `High Risk`) with transparent reasons.
- Visualize subject-wise performance, attendance-vs-marks trends, and factor contributions.
- Support both single-student forecasting and batch CSV/JSON uploads with validation.
- Uphold Responsible AI principles using synthetic data and privacy-preserving design.

## 3. Key Features
1. **Single Student Performance Forecasting** with quick sample student profiles.
2. **Performance Category & Risk Classification** with transparent threshold logic.
3. **Interactive Plotly Charts** (score gauge, subject comparison vs. class average, factor impact).
4. **Personalized Study Recommendations** (rule-based engine + optional Groq AI Study Mentor).
5. **Batch CSV / JSON Upload** with automatic cleaning, duplicate removal, median imputation, and downloadable forecast reports.
6. **Model Evaluation Dashboard** comparing candidate ML algorithms with real MAE, RMSE, and R² metrics.
7. **Session Prediction History** for comparing multiple student scenarios side-by-side.
8. **Input Validation & Responsible AI Safeguards** (strict range checks, zero hardcoded secrets, no real PII).

## 4. Technology Stack
- **Language:** Python 3.13
- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Plotly
- **Optional AI Mentor:** Groq API (`python-dotenv` + `groq`)
- **Testing:** Pytest
- **Deployment:** GitHub + Streamlit Community Cloud

## 5. Project Structure
```text
Intelligent-Performance-Forecasting/
├── app.py                     # Streamlit web frontend
├── model.py                   # Model loading, inference, explanation & Groq mentor
├── train_model.py             # Trains & evaluates 3 ML models, saves model.pkl
├── generate_data.py           # Generates 100 synthetic student records
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── project-plan.md            # Planning, scope, and architecture workflow
├── test-log.md                # Recorded test cases and results
├── .gitignore                 # Excludes .venv, __pycache__, .env, secrets, *.zip
├── .env.example               # Template for optional GROQ_API_KEY
├── .streamlit/
│   └── config.toml            # Clean UI theme configuration
├── data/
│   └── dataset.csv            # 100 synthetic student records
├── models/
│   ├── model.pkl              # Trained best model bundle
│   └── metrics.json           # Evaluation metrics JSON
├── prompts/
│   └── prompts.md             # Documented AI prompts
├── utils/
│   ├── __init__.py
│   └── data_processing.py     # Validation, cleaning, categorization, risk & advice
├── tests/
│   └── test_app.py            # 12 automated pytest test cases
└── screenshots/               # Folder for UI screenshots
```

## 6. Dataset Details
- **File:** `data/dataset.csv`
- **Size:** 100 synthetic student records (`STU001`–`STU100`)
- **Features:** `attendance_pct`, `previous_marks`, `assignment_score`, `study_hours_per_week`, `participation_score`, `math_score`, `science_score`, `english_score`, `computing_score`
- **Target:** `final_score` (`0–100`)
- **Disclaimer:** All records are artificially generated using `generate_data.py` for educational demonstration and do **not** represent real student data.

## 7. Machine Learning Workflow & Evaluation
Using an **80/20 train-test split** (`random_state=42`), three regression algorithms were trained and evaluated on the held-out test set:

| Model | MAE | RMSE | R² Score | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Linear Regression** | **2.2676** | **3.0553** | **0.9329** | **Selected Best Model** |
| Random Forest Regressor | 3.6000 | 4.6552 | 0.8443 | Evaluated |
| Decision Tree Regressor | 5.6954 | 7.1275 | 0.6351 | Evaluated |

## 8. Local Setup & Run Commands (VS Code)

```powershell
# 1. Open the project folder
cd Intelligent-Performance-Forecasting

# 2. Create & activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Generate dataset & retrain model
python generate_data.py
python train_model.py

# 5. Compile-check and run automated tests
python -m py_compile app.py model.py train_model.py generate_data.py utils\data_processing.py tests\test_app.py
pytest -v tests\test_app.py

# 6. Launch the Streamlit web app
streamlit run app.py
```

## 9. Testing Results
- Executed `pytest -v tests\test_app.py` across **12 test cases** covering normal profiles, missing fields, invalid/negative/NaN inputs, zero/max boundaries, attendance edge cases, and batch CSV validation.
- **Result:** All **12 tests passed** (see [`test-log.md`](test-log.md)).

## 10. Screenshots
Add screenshots of your running Streamlit tabs into `screenshots/` (for example: `screenshots/forecast-dashboard.png`, `screenshots/batch-upload.png`) and link them here before final submission.

## 11. Repository & Live Deployment Links
- **GitHub Repository:** `https://github.com/<your-username>/Intelligent-Performance-Forecasting` *(update after pushing)*
- **Live Streamlit App:** `https://<your-app-name>.streamlit.app` *(update after deploying)*

## 12. Limitations & Future Enhancements
- **Limitations:** Trained on 100 synthetic records rather than longitudinal institutional cohorts; predictions do not capture external personal or socio-economic factors.
- **Future Enhancements:** Multi-semester time-series forecasting, LMS/Google Classroom integration with institution consent, and educator feedback loops.

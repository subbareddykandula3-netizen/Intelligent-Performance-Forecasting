# Test Log — Intelligent Performance Forecasting & Decision Support System

**Test Environment:** Python 3.13.15, pytest 9.2.0, Windows  
**Test Command:** `.\.venv\Scripts\python.exe -m pytest -v tests\test_app.py`  
**Result:** **12 passed in 5.67s**

| Test ID | Category | Scenario Description | Expected Behavior | Status |
| :--- | :--- | :--- | :--- | :--- |
| TC01 | Normal Input | High-performing student (96% attendance, 92 prev marks, 25 study hrs) | Score 80–100, Excellent/Good category, Low Risk | PASS |
| TC02 | Normal Input | Struggling student (52% attendance, 38 prev marks, 4 study hrs) | Score < 55, High Risk, >= 3 actionable recommendations | PASS |
| TC03 | Missing Value | Missing `attendance_pct` key in input dictionary | Validation fails with clear `attendance_pct` error | PASS |
| TC04 | Missing Value | `math_score=None` passed to validator | Validation fails with clear `math_score` error | PASS |
| TC05 | Invalid Input | Negative attendance (`-5`) and study hours above max (`80`) | Validation rejects both out-of-range fields | PASS |
| TC06 | Invalid Input | Non-numeric string (`"abc"`) and `NaN` score | Validation rejects non-numeric and NaN inputs | PASS |
| TC07 | Extreme Value | All indicators set to minimum boundary (`0.0`) | Prediction stays in `[0, 100]`, Needs Improvement, High Risk | PASS |
| TC08 | Extreme Value | All scores `100.0`, study hours `60.0` | Prediction 85–100, Excellent, Low Risk | PASS |
| TC09 | Edge Case | High previous marks (`88.0`) but critically low attendance (`50.0%`) | Flagged as High Risk due to attendance rule | PASS |
| TC10 | Edge Case | Category threshold boundaries (`85.0`, `70.0`, `50.0`, `49.9`) | Maps accurately to Excellent / Good / Average / Needs Improvement | PASS |
| TC11 | Batch Upload | CSV with 1 duplicate `student_id` and 1 missing numeric cell | Removes duplicate, median-imputes missing value, predicts all rows | PASS |
| TC12 | Invalid Batch | DataFrame missing required feature columns | Raises `ValueError` listing missing columns | PASS |

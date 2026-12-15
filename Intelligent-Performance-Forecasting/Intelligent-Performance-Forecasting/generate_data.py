"""
Synthetic Student Dataset Generator.

Generates a reproducible synthetic dataset (~100 records) for the
Intelligent Performance Forecasting & Decision Support System.

IMPORTANT: All records created by this script are 100% synthetic data
generated for academic demonstration and model prototyping. They do NOT
represent real students or real institutional records.
"""

from pathlib import Path
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_PATH = DATA_DIR / "dataset.csv"


def generate_synthetic_students(num_students: int = 100, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic dataset of student academic indicators."""
    rng = np.random.default_rng(seed)

    # Latent academic consistency factor creates realistic correlations
    # across attendance, study habits, subjects, and final performance.
    student_ids = [f"STU{idx:03d}" for idx in range(1, num_students + 1)]
    latent_ability = rng.normal(loc=0.65, scale=0.17, size=num_students)
    latent_ability = np.clip(latent_ability, 0.22, 0.98)

    attendance_pct = np.clip(
        52 + 44 * latent_ability + rng.normal(0, 7.5, num_students),
        35,
        100,
    ).round(1)

    study_hours_per_week = np.clip(
        3 + 24 * latent_ability + rng.normal(0, 3.5, num_students),
        1.5,
        38.0,
    ).round(1)

    previous_marks = np.clip(
        25 + 68 * latent_ability + rng.normal(0, 6.5, num_students),
        25,
        99,
    ).round(1)

    assignment_score = np.clip(
        28 + 66 * latent_ability + rng.normal(0, 7.0, num_students),
        25,
        100,
    ).round(1)

    participation_score = np.clip(
        24 + 68 * latent_ability + rng.normal(0, 9.0, num_students),
        20,
        100,
    ).round(1)

    math_score = np.clip(
        previous_marks + rng.normal(0, 7.5, num_students),
        20,
        100,
    ).round(1)

    science_score = np.clip(
        previous_marks + rng.normal(1.0, 7.0, num_students),
        20,
        100,
    ).round(1)

    english_score = np.clip(
        0.7 * previous_marks + 0.3 * participation_score + rng.normal(2.0, 6.5, num_students),
        25,
        100,
    ).round(1)

    computing_score = np.clip(
        0.65 * previous_marks + 0.35 * assignment_score + rng.normal(1.5, 7.0, num_students),
        20,
        100,
    ).round(1)

    subject_avg = (math_score + science_score + english_score + computing_score) / 4.0

    # Target: final_score combines prior performance, subject mastery, attendance,
    # assignments, study effort, participation, and realistic exam-day variance.
    study_component = np.clip((study_hours_per_week / 30.0) * 100.0, 0, 100)
    final_score = (
        0.28 * previous_marks
        + 0.30 * subject_avg
        + 0.16 * assignment_score
        + 0.13 * attendance_pct
        + 0.08 * study_component
        + 0.05 * participation_score
        + rng.normal(0, 2.8, num_students)
    )
    final_score = np.clip(final_score, 18, 99.5).round(1)

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "attendance_pct": attendance_pct,
            "previous_marks": previous_marks,
            "assignment_score": assignment_score,
            "study_hours_per_week": study_hours_per_week,
            "participation_score": participation_score,
            "math_score": math_score,
            "science_score": science_score,
            "english_score": english_score,
            "computing_score": computing_score,
            "final_score": final_score,
        }
    )
    return df


def main() -> None:
    """Generate and save the synthetic dataset to data/dataset.csv."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_students(num_students=100, seed=42)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(df)} synthetic student records at: {OUTPUT_PATH}")
    print("Note: Synthetic demonstration data only — not real student information.")
    print(df.describe().round(2).loc[["mean", "min", "max"]])


if __name__ == "__main__":
    main()

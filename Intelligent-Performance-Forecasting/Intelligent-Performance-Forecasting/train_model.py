"""
Model Training & Evaluation Script.

Trains and compares three regression models on the synthetic student dataset:
1. Linear Regression
2. Random Forest Regressor
3. Decision Tree Regressor

Evaluates using MAE, RMSE, and R², selects the best model, and saves
the trained artifact to models/model.pkl and evaluation metrics to models/metrics.json.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from utils.data_processing import FEATURE_COLUMNS, TARGET_COLUMN, clean_dataset, load_dataset


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"


def compute_feature_importances(model: Any, x_train: pd.DataFrame) -> Dict[str, float]:
    """Extract normalized feature importance weights for tree or linear models."""
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_, dtype=float)
        stds = x_train[FEATURE_COLUMNS].std(ddof=0).to_numpy(dtype=float)
        stds = np.where(stds == 0, 1.0, stds)
        raw = np.abs(coefs * stds)
    else:
        raw = np.ones(len(FEATURE_COLUMNS), dtype=float)

    total = float(raw.sum())
    if total <= 0:
        weights = np.ones(len(FEATURE_COLUMNS), dtype=float) / len(FEATURE_COLUMNS)
    else:
        weights = raw / total

    return {
        col: round(float(weight), 4)
        for col, weight in zip(FEATURE_COLUMNS, weights)
    }


def evaluate_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[str, Any, List[Dict[str, Any]]]:
    """Train candidate models, evaluate on the test set, and return the best model."""
    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, max_depth=8, random_state=42
        ),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=6, random_state=42
        ),
    }

    results: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}

    for name, estimator in candidates.items():
        estimator.fit(x_train, y_train)
        preds = np.clip(estimator.predict(x_test), 0.0, 100.0)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))

        results.append(
            {
                "model_name": name,
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "r2": round(r2, 4),
            }
        )
        trained_models[name] = estimator

    # Select best model by highest R², breaking ties with lowest RMSE
    results_sorted = sorted(results, key=lambda r: (-r["r2"], r["rmse"]))
    best_name = results_sorted[0]["model_name"]
    best_model = trained_models[best_name]
    return best_name, best_model, results_sorted


def train_and_save(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> Dict[str, Any]:
    """Run the full training pipeline and persist the model bundle."""
    raw_df = load_dataset(data_path)
    df, clean_report = clean_dataset(raw_df, require_target=True)

    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    best_name, best_model, metrics = evaluate_models(x_train, x_test, y_train, y_test)
    importances = compute_feature_importances(best_model, x_train)

    dataset_stats = {
        "record_count": int(len(df)),
        "train_count": int(len(x_train)),
        "test_count": int(len(x_test)),
        "feature_means": {col: round(float(df[col].mean()), 2) for col in FEATURE_COLUMNS},
        "target_mean": round(float(y.mean()), 2),
        "target_min": round(float(y.min()), 2),
        "target_max": round(float(y.max()), 2),
        "cleaning_report": clean_report,
    }

    bundle: Dict[str, Any] = {
        "model": best_model,
        "best_model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics,
        "feature_importances": importances,
        "dataset_stats": dataset_stats,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)

    metrics_payload = {
        "best_model": best_name,
        "models": metrics,
        "feature_importances": importances,
        "dataset_stats": dataset_stats,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return bundle


def main() -> None:
    """CLI entry point for model training."""
    bundle = train_and_save()
    print("=== Model Evaluation Summary (80/20 Train-Test Split) ===")
    for row in bundle["metrics"]:
        print(
            f"- {row['model_name']:24s} | MAE: {row['mae']:.4f} | "
            f"RMSE: {row['rmse']:.4f} | R2: {row['r2']:.4f}"
        )
    print(f"\nSelected Best Model: {bundle['best_model_name']}")
    print(f"Saved model bundle to: {MODEL_PATH}")
    print(f"Saved metrics JSON to: {METRICS_PATH}")


if __name__ == "__main__":
    main()

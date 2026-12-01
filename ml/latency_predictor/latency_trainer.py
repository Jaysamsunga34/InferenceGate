"""
Empirical Latency Predictor for InferenceGate.
Trained directly on genuine measured inference telemetry from Apple Silicon Metal GPU.
Evaluates Ridge Regression and Gradient Boosting Regressor, reporting real MAE, RMSE, and R².
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_PATH = os.path.join(BASE_DIR, "experiments/results/empirical_model_evaluations.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "ml/artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def train_empirical_latency_predictor():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Empirical data not found at {DATA_PATH}")

    df_all = pd.read_csv(DATA_PATH)
    # Strictly exclude external_public_60 from training/tuning
    df = df_all[df_all["dataset"] == "internal_heldout_90"].copy()
    print(f"Loaded {len(df)} internal empirical telemetry records (excluded {len(df_all) - len(df)} external held-out records).")

    features = [
        "model_params_b",
        "model_quant_bits",
        "model_is_local",
        "is_resident",
        "input_tokens",
        "output_tokens",
        "queue_depth",
    ]

    # Map available columns to feature set
    df["is_resident"] = 1
    df["input_tokens"] = df["estimated_tokens"]
    df["output_tokens"] = df["actual_tokens_out"]
    df["queue_depth"] = 0

    X = df[features]
    y = df["measured_duration_ms"]

    np.random.seed(42)
    indices = np.random.permutation(len(df))
    split_idx = int(len(df) * 0.75)
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    # 1. Baseline Heuristic
    # Formula: base 100ms + (tokens * 3.5ms)
    base_preds = 100.0 + (X_test["output_tokens"] * 3.5)
    base_mae = mean_absolute_error(y_test, base_preds)
    base_rmse = np.sqrt(mean_squared_error(y_test, base_preds))
    base_r2 = r2_score(y_test, base_preds)

    # 2. Ridge Regression
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    ridge_preds = ridge.predict(X_test)
    ridge_mae = mean_absolute_error(y_test, ridge_preds)
    ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_preds))
    ridge_r2 = r2_score(y_test, ridge_preds)

    # 3. Gradient Boosting Regressor
    hgb = HistGradientBoostingRegressor(max_iter=100, max_depth=4, random_state=42)
    hgb.fit(X_train, y_train)
    hgb_preds = hgb.predict(X_test)
    hgb_mae = mean_absolute_error(y_test, hgb_preds)
    hgb_rmse = np.sqrt(mean_squared_error(y_test, hgb_preds))
    hgb_r2 = r2_score(y_test, hgb_preds)

    results = {
        "Baseline_Heuristic": {
            "mae_ms": round(float(base_mae), 2),
            "rmse_ms": round(float(base_rmse), 2),
            "r2_score": round(float(base_r2), 4),
            "provenance": "Rule heuristic on output tokens",
        },
        "Ridge_Regression": {
            "mae_ms": round(float(ridge_mae), 2),
            "rmse_ms": round(float(ridge_rmse), 2),
            "r2_score": round(float(ridge_r2), 4),
            "provenance": "Linear model on genuine Metal GPU telemetry",
        },
        "Gradient_Boosting_Regressor": {
            "mae_ms": round(float(hgb_mae), 2),
            "rmse_ms": round(float(hgb_rmse), 2),
            "r2_score": round(float(hgb_r2), 4),
            "provenance": "Ensemble regressor on genuine Metal GPU telemetry",
        }
    }

    print("\n" + "=" * 65)
    print(" EMPIRICAL LATENCY PREDICTOR BENCHMARK (REAL HARDWARE TELEMETRY)")
    print("=" * 65)
    for name, r in results.items():
        print(f"Model: {name:32s} | MAE: {r['mae_ms']:6.2f} ms | RMSE: {r['rmse_ms']:6.2f} ms | R²: {r['r2_score']:.4f}")

    best_model = hgb if hgb_mae < ridge_mae else ridge
    joblib.dump(best_model, os.path.join(ARTIFACTS_DIR, "latency_predictor.joblib"))
    with open(os.path.join(ARTIFACTS_DIR, "latency_predictor_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(ARTIFACTS_DIR, "latency_features.json"), "w") as f:
        json.dump(features, f, indent=2)

    return results


if __name__ == "__main__":
    train_empirical_latency_predictor()

"""
Empirical Model Quality Predictor for InferenceGate.
Trained directly on genuine benchmark evaluation outcomes from Apple Silicon Metal GPU.
Evaluates Platt-scaled probability calibration, Brier Score, and Expected Calibration Error (ECE).
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_PATH = os.path.join(BASE_DIR, "experiments/results/empirical_model_evaluations.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "ml/artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

CATEGORIES = ["math_reasoning", "coding", "question_answering", "summarization", "classification", "general"]


def compute_ece(y_true, y_prob, n_bins=10):
    bin_limits = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        idx = (y_prob >= bin_limits[i]) & (y_prob < bin_limits[i + 1])
        if np.sum(idx) > 0:
            bin_acc = np.mean(y_true[idx])
            bin_conf = np.mean(y_prob[idx])
            ece += (np.sum(idx) / n) * np.abs(bin_acc - bin_conf)
    return float(ece)


def train_empirical_quality_predictor():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Empirical data not found at {DATA_PATH}")

    df_all = pd.read_csv(DATA_PATH)
    # Strictly exclude external_public_60 from training/tuning to prevent leakage
    df = df_all[df_all["dataset"] == "internal_heldout_90"].copy()
    print(f"Loaded {len(df)} internal empirical evaluation records (excluded {len(df_all) - len(df)} external held-out records).")

    # Featurize
    feat_records = []
    for _, row in df.iterrows():
        feat = {
            "prompt_length": row["prompt_length"],
            "estimated_tokens": row["estimated_tokens"],
            "complexity_score": 2.0 if row["category"] in ["math_reasoning", "coding"] else 1.0,
            "model_params_b": row["model_params_b"],
            "model_quant_bits": row["model_quant_bits"],
            "model_is_local": row["model_is_local"],
            "success": row["success"],
        }
        for c in CATEGORIES:
            feat[f"cat_{c}"] = 1 if row["category"] == c else 0
        feat_records.append(feat)

    df_feats = pd.DataFrame(feat_records)
    feature_cols = [c for c in df_feats.columns if c != "success"]

    # 75% Train, 25% Test split
    np.random.seed(42)
    indices = np.random.permutation(len(df_feats))
    split_idx = int(len(df_feats) * 0.75)
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]

    X_train = df_feats.iloc[train_idx][feature_cols]
    y_train = df_feats.iloc[train_idx]["success"]
    X_test = df_feats.iloc[test_idx][feature_cols]
    y_test = df_feats.iloc[test_idx]["success"]

    # 1. Baseline Heuristic: predict based on parameter threshold
    base_probs = (X_test["model_params_b"] / 2.0).clip(0.1, 0.9)
    base_preds = (base_probs >= 0.35).astype(int)
    base_acc = accuracy_score(y_test, base_preds)
    base_brier = brier_score_loss(y_test, base_probs)
    base_ece = compute_ece(y_test.values, base_probs.values)

    # 2. Calibrated Random Forest (captures category x model_params x quant interactions)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    calibrated_rf = CalibratedClassifierCV(estimator=rf, method="sigmoid", cv=3)
    calibrated_rf.fit(X_train, y_train)

    rf_probs = calibrated_rf.predict_proba(X_test)[:, 1]
    rf_preds = (rf_probs >= 0.35).astype(int)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_brier = brier_score_loss(y_test, rf_probs)
    rf_auc = roc_auc_score(y_test, rf_probs) if len(set(y_test)) > 1 else 0.5
    rf_ece = compute_ece(y_test.values, rf_probs)

    results = {
        "Baseline_Heuristic": {
            "accuracy": round(float(base_acc), 4),
            "brier_score": round(float(base_brier), 4),
            "ece": round(float(base_ece), 4),
            "provenance": "Rule heuristic on parameter size",
        },
        "Calibrated_Random_Forest": {
            "accuracy": round(float(rf_acc), 4),
            "roc_auc": round(float(rf_auc), 4),
            "brier_score": round(float(rf_brier), 4),
            "ece": round(float(rf_ece), 4),
            "provenance": "Trained on genuine Apple Silicon internal inference results",
        }
    }

    print("\n" + "=" * 65)
    print(" EMPIRICAL QUALITY PREDICTOR BENCHMARK (REAL DATA)")
    print("=" * 65)
    for name, r in results.items():
        print(f"Model: {name:32s} | Acc: {r['accuracy']} | Brier: {r['brier_score']} | ECE: {r['ece']}")

    joblib.dump(calibrated_rf, os.path.join(ARTIFACTS_DIR, "quality_predictor.joblib"))
    with open(os.path.join(ARTIFACTS_DIR, "quality_predictor_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(ARTIFACTS_DIR, "quality_features.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)

    return results


if __name__ == "__main__":
    train_empirical_quality_predictor()

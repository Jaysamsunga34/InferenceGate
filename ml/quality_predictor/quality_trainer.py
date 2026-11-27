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

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} genuine empirical evaluation records.")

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

    # 2. Calibrated Logistic Regression
    lr = LogisticRegression(max_iter=500, C=1.0, random_state=42)
    calibrated_lr = CalibratedClassifierCV(estimator=lr, method="sigmoid", cv=3)
    calibrated_lr.fit(X_train, y_train)

    lr_probs = calibrated_lr.predict_proba(X_test)[:, 1]
    lr_preds = (lr_probs >= 0.30).astype(int)
    lr_acc = accuracy_score(y_test, lr_preds)
    lr_brier = brier_score_loss(y_test, lr_probs)
    lr_auc = roc_auc_score(y_test, lr_probs) if len(set(y_test)) > 1 else 0.5
    lr_ece = compute_ece(y_test.values, lr_probs)

    results = {
        "Baseline_Heuristic": {
            "accuracy": round(float(base_acc), 4),
            "brier_score": round(float(base_brier), 4),
            "ece": round(float(base_ece), 4),
            "provenance": "Rule heuristic on parameter size",
        },
        "Calibrated_Logistic_Regression": {
            "accuracy": round(float(lr_acc), 4),
            "roc_auc": round(float(lr_auc), 4),
            "brier_score": round(float(lr_brier), 4),
            "ece": round(float(lr_ece), 4),
            "provenance": "Trained on genuine Apple Silicon inference results",
        }
    }

    print("\n" + "=" * 65)
    print(" EMPIRICAL QUALITY PREDICTOR BENCHMARK (REAL DATA)")
    print("=" * 65)
    for name, r in results.items():
        print(f"Model: {name:32s} | Acc: {r['accuracy']} | Brier: {r['brier_score']} | ECE: {r['ece']}")

    joblib.dump(calibrated_lr, os.path.join(ARTIFACTS_DIR, "quality_predictor.joblib"))
    with open(os.path.join(ARTIFACTS_DIR, "quality_predictor_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(ARTIFACTS_DIR, "quality_features.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)

    return results


if __name__ == "__main__":
    train_empirical_quality_predictor()

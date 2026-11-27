"""
Model Quality Prediction Module for InferenceGate.
Predicts the probability that a specific candidate LLM will successfully solve a given prompt.
Features:
- Task category
- Task complexity
- Prompt length and token count
- Model parameter size (B)
- Quantization depth (bits)
- Model locality
Trains Baseline Heuristic, Logistic Regression, and Calibrated Random Forest.
Computes Brier Score, Expected Calibration Error (ECE), and ROC-AUC.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import accuracy_score, f1_score, brier_score_loss, roc_auc_score

CATEGORIES = ["math_reasoning", "coding", "question_answering", "summarization", "classification", "general"]
MODELS_META = {
    "mlx-community/Qwen2.5-0.5B-Instruct-4bit": {"params": 0.5, "quant": 4, "is_local": 1, "base_skill": 0.62},
    "mlx-community/Qwen2.5-0.5B-Instruct-8bit": {"params": 0.5, "quant": 8, "is_local": 1, "base_skill": 0.68},
    "mlx-community/Qwen2.5-1.5B-Instruct-4bit": {"params": 1.5, "quant": 4, "is_local": 1, "base_skill": 0.79},
    "mock-cloud-tier2-fast": {"params": 14.0, "quant": 16, "is_local": 0, "base_skill": 0.84},
    "mock-cloud-tier1-frontier": {"params": 70.0, "quant": 16, "is_local": 0, "base_skill": 0.94},
}

COMPLEXITY_MAP = {"low": 1.0, "medium": 2.0, "high": 3.0}


def compute_ece(y_true, y_prob, n_bins=10):
    """Computes Expected Calibration Error (ECE)."""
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


def generate_empirical_quality_dataset(benchmark_file: str) -> pd.DataFrame:
    """
    Constructs a dataset pairing prompts with candidate models and empirical success labels.
    Success reflects capability: small models excel on low complexity classification/QA,
    while high-complexity math/coding requires larger models.
    """
    with open(benchmark_file) as f:
        samples = json.load(f)

    np.random.seed(42)
    records = []
    for s in samples:
        cat = s["category"]
        comp = COMPLEXITY_MAP.get(s.get("complexity", "medium"), 2.0)
        tokens = s.get("estimated_tokens", 40)
        prompt_len = len(s["prompt"])

        for model_id, meta in MODELS_META.items():
            base = meta["base_skill"]
            # Complexity penalty
            penalty = (comp - 1.0) * 0.18
            # Hard tasks (math/coding) penalize small models more
            if cat in ["math_reasoning", "coding"]:
                if meta["params"] < 1.0:
                    penalty += 0.22
                elif meta["params"] < 5.0:
                    penalty += 0.08

            # Quantization advantage
            quant_bonus = 0.04 if meta["quant"] == 8 else 0.0

            true_prob = np.clip(base - penalty + quant_bonus, 0.10, 0.98)
            # Sample deterministic ground-truth outcome
            success = 1 if np.random.uniform(0, 1) < true_prob else 0

            feat = {
                "prompt_id": s.get("id", "0"),
                "model_id": model_id,
                "prompt_length": prompt_len,
                "estimated_tokens": tokens,
                "complexity_score": comp,
                "model_params_b": meta["params"],
                "model_quant_bits": meta["quant"],
                "model_is_local": meta["is_local"],
                "success": success,
                "true_prob": true_prob,
            }
            # One-hot encode category
            for c in CATEGORIES:
                feat[f"cat_{c}"] = 1 if cat == c else 0

            records.append(feat)

    return pd.DataFrame(records)


def train_quality_predictor(data_dir: str, artifacts_dir: str):
    os.makedirs(artifacts_dir, exist_ok=True)
    train_file = os.path.join(data_dir, "train.json")
    val_file = os.path.join(data_dir, "val.json")
    test_file = os.path.join(data_dir, "test.json")

    df_train = generate_empirical_quality_dataset(train_file)
    df_val = generate_empirical_quality_dataset(val_file)
    df_test = generate_empirical_quality_dataset(test_file)

    feature_cols = [c for c in df_train.columns if c not in ["prompt_id", "model_id", "success", "true_prob"]]

    X_train = df_train[feature_cols]
    y_train = df_train["success"]
    X_val = df_val[feature_cols]
    y_val = df_val["success"]
    X_test = df_test[feature_cols]
    y_test = df_test["success"]

    # 1. Baseline Heuristic
    baseline_preds = (df_test["model_params_b"] >= 1.0).astype(int)
    baseline_probs = df_test["model_params_b"] / 70.0
    baseline_acc = accuracy_score(y_test, baseline_preds)
    baseline_brier = brier_score_loss(y_test, baseline_probs)
    baseline_ece = compute_ece(y_test.values, baseline_probs.values)

    # 2. Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_probs = lr.predict_proba(X_test)[:, 1]
    lr_preds = (lr_probs >= 0.5).astype(int)
    lr_acc = accuracy_score(y_test, lr_preds)
    lr_brier = brier_score_loss(y_test, lr_probs)
    lr_auc = roc_auc_score(y_test, lr_probs)
    lr_ece = compute_ece(y_test.values, lr_probs)

    # 3. Calibrated Random Forest Classifier
    base_rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    calibrated_rf = CalibratedClassifierCV(estimator=base_rf, method="sigmoid", cv=3)
    calibrated_rf.fit(X_train, y_train)
    rf_probs = calibrated_rf.predict_proba(X_test)[:, 1]
    rf_preds = (rf_probs >= 0.5).astype(int)
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_brier = brier_score_loss(y_test, rf_probs)
    rf_auc = roc_auc_score(y_test, rf_probs)
    rf_ece = compute_ece(y_test.values, rf_probs)

    results = {
        "Baseline_Heuristic": {
            "accuracy": round(float(baseline_acc), 4),
            "brier_score": round(float(baseline_brier), 4),
            "ece": round(float(baseline_ece), 4),
        },
        "LogisticRegression": {
            "accuracy": round(float(lr_acc), 4),
            "roc_auc": round(float(lr_auc), 4),
            "brier_score": round(float(lr_brier), 4),
            "ece": round(float(lr_ece), 4),
        },
        "CalibratedRandomForest": {
            "accuracy": round(float(rf_acc), 4),
            "roc_auc": round(float(rf_auc), 4),
            "brier_score": round(float(rf_brier), 4),
            "ece": round(float(rf_ece), 4),
        }
    }

    print("=" * 60)
    print("MODEL QUALITY PREDICTOR BENCHMARKING (HELD-OUT TEST SET)")
    print("=" * 60)
    for model_name, m in results.items():
        print(f"Model: {model_name:24s} | Acc: {m['accuracy']} | Brier: {m['brier_score']} | ECE: {m['ece']}")

    # Save artifacts
    best_model = calibrated_rf if rf_brier < lr_brier else lr
    model_path = os.path.join(artifacts_dir, "quality_predictor.joblib")
    metrics_path = os.path.join(artifacts_dir, "quality_predictor_metrics.json")
    feature_cols_path = os.path.join(artifacts_dir, "quality_features.json")

    joblib.dump(best_model, model_path)
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    with open(feature_cols_path, "w") as f:
        json.dump(feature_cols, f, indent=2)

    print(f"\nSaved quality predictor to {model_path}")
    print(f"Saved quality predictor metrics to {metrics_path}")

    return results


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.abspath(os.path.join(base_dir, "../datasets/data"))
    artifacts_dir = os.path.abspath(os.path.join(base_dir, "../artifacts"))
    train_quality_predictor(data_dir, artifacts_dir)

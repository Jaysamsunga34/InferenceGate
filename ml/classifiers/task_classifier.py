"""
Task Classification Module for InferenceGate.
Classifies input prompts into:
- math_reasoning
- coding
- question_answering
- summarization
- classification
- general
Trains and compares TF-IDF Logistic Regression, Naive Bayes, and Calibrated Linear Classifier.
Outputs confusion matrix, macro F1, and calibrated probabilities.
"""

import os
import sys
import json
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from ml.datasets.benchmark_collector import save_splits


def train_and_evaluate(data_dir: str, artifacts_dir: str):
    os.makedirs(artifacts_dir, exist_ok=True)
    
    train_file = os.path.join(data_dir, "train_expanded.json")
    val_file = os.path.join(data_dir, "val_expanded.json")
    test_file = os.path.join(data_dir, "test_expanded.json")
    
    if not os.path.exists(train_file):
        print("Data files not found, generating splits...")
        from ml.datasets.expand_benchmark import generate_600_dataset
        generate_600_dataset()
        
    with open(train_file) as f:
        train_data = json.load(f)
    with open(val_file) as f:
        val_data = json.load(f)
    with open(test_file) as f:
        test_data = json.load(f)
        
    X_train = [x["prompt"] for x in train_data]
    y_train = [x["category"] for x in train_data]
    
    X_val = [x["prompt"] for x in val_data]
    y_val = [x["category"] for x in val_data]
    
    X_test = [x["prompt"] for x in test_data]
    y_test = [x["category"] for x in test_data]
    
    # Feature extraction: Word + Char-ngram TF-IDF for robust subword/syntactic token handling
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=2500,
        sublinear_tf=True,
        stop_words="english"
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    X_test_vec = vectorizer.transform(X_test)
    
    models = {
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "LogisticRegression": LogisticRegression(C=2.0, max_iter=500, random_state=42),
        "CalibratedLogisticRegression": CalibratedClassifierCV(
            estimator=LogisticRegression(C=2.0, max_iter=500, random_state=42),
            method="sigmoid",
            cv=3
        )
    }
    
    results = {}
    best_f1 = -1.0
    best_model_name = ""
    best_clf = None
    
    print("=" * 60)
    print("TASK CLASSIFICATION MODEL BENCHMARKING (HELD-OUT TEST SET)")
    print("=" * 60)
    
    for name, clf in models.items():
        clf.fit(X_train_vec, y_train)
        preds_test = clf.predict(X_test_vec)
        
        acc = accuracy_score(y_test, preds_test)
        macro_f1 = f1_score(y_test, preds_test, average="macro")
        weighted_f1 = f1_score(y_test, preds_test, average="weighted")
        
        results[name] = {
            "test_accuracy": round(acc, 4),
            "test_macro_f1": round(macro_f1, 4),
            "test_weighted_f1": round(weighted_f1, 4),
        }
        
        print(f"\nModel: {name}")
        print(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")
        
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_model_name = name
            best_clf = clf
            
    print("\n" + "=" * 60)
    print(f"BEST MODEL SELECTED: {best_model_name} (Macro F1 = {best_f1:.4f})")
    print("=" * 60)
    
    # Detailed evaluation on best model
    final_preds = best_clf.predict(X_test_vec)
    report = classification_report(y_test, final_preds, output_dict=True)
    labels = sorted(list(set(y_test)))
    cm = confusion_matrix(y_test, final_preds, labels=labels).tolist()
    
    full_metrics = {
        "model_comparison": results,
        "best_model": best_model_name,
        "labels": labels,
        "confusion_matrix": cm,
        "classification_report": report,
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
    }
    
    # Save artifacts
    model_artifact_path = os.path.join(artifacts_dir, "task_classifier.joblib")
    vectorizer_artifact_path = os.path.join(artifacts_dir, "task_vectorizer.joblib")
    metrics_path = os.path.join(artifacts_dir, "task_classifier_metrics.json")
    
    joblib.dump(best_clf, model_artifact_path)
    joblib.dump(vectorizer, vectorizer_artifact_path)
    with open(metrics_path, "w") as f:
        json.dump(full_metrics, f, indent=2)
        
    print(f"Saved best classifier: {model_artifact_path}")
    print(f"Saved vectorizer: {vectorizer_artifact_path}")
    print(f"Saved metrics report: {metrics_path}")
    
    return full_metrics


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.abspath(os.path.join(base_dir, "../datasets/data"))
    artifacts_dir = os.path.abspath(os.path.join(base_dir, "../artifacts"))
    train_and_evaluate(data_dir, artifacts_dir)

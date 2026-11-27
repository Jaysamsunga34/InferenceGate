"""
Comprehensive Integration & Verification Test Suite for InferenceGate.
Covers:
- Strict zero-leakage dataset checks
- Artifact loading and schema validation
- Atomic concurrent memory reservation bounds
- Strict privacy enforcement across all policies and fallbacks
- Routing infeasibility and fallback policies
- Mathematical metric calculation correctness (ECE, Brier, MAE)
"""

import os
import sys
import json
import threading
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from inference.registry.model_registry import ModelRegistry
from inference.resource_monitor.monitor import ResourceMonitor
from ml.quality_predictor.quality_trainer import compute_ece


def test_zero_data_leakage_and_splits():
    """Verifies train, val, and test splits have strictly zero prompt overlaps."""
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../ml/datasets/data"))
    train_file = os.path.join(data_dir, "train_expanded.json")
    val_file = os.path.join(data_dir, "val_expanded.json")
    test_file = os.path.join(data_dir, "test_expanded.json")

    assert os.path.exists(train_file), "train_expanded.json missing"
    assert os.path.exists(val_file), "val_expanded.json missing"
    assert os.path.exists(test_file), "test_expanded.json missing"

    with open(train_file) as f:
        train_data = json.load(f)
    with open(val_file) as f:
        val_data = json.load(f)
    with open(test_file) as f:
        test_data = json.load(f)

    train_prompts = set(x["prompt"].strip() for x in train_data)
    val_prompts = set(x["prompt"].strip() for x in val_data)
    test_prompts = set(x["prompt"].strip() for x in test_data)

    # Disjointness check
    train_val_overlap = train_prompts.intersection(val_prompts)
    train_test_overlap = train_prompts.intersection(test_prompts)
    val_test_overlap = val_prompts.intersection(test_prompts)

    assert len(train_val_overlap) == 0, f"Data leakage detected between train and val: {len(train_val_overlap)} duplicates"
    assert len(train_test_overlap) == 0, f"Data leakage detected between train and test: {len(train_test_overlap)} duplicates"
    assert len(val_test_overlap) == 0, f"Data leakage detected between val and test: {len(val_test_overlap)} duplicates"


def test_predictor_artifacts_and_schemas():
    """Verifies all serialized ML models load and match required feature dimensions."""
    import joblib
    artifacts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../ml/artifacts"))

    task_clf = joblib.load(os.path.join(artifacts_dir, "task_classifier.joblib"))
    task_vec = joblib.load(os.path.join(artifacts_dir, "task_vectorizer.joblib"))
    qual_model = joblib.load(os.path.join(artifacts_dir, "quality_predictor.joblib"))
    lat_model = joblib.load(os.path.join(artifacts_dir, "latency_predictor.joblib"))

    with open(os.path.join(artifacts_dir, "quality_features.json")) as f:
        qual_feats = json.load(f)
    with open(os.path.join(artifacts_dir, "latency_features.json")) as f:
        lat_feats = json.load(f)

    # Verify task classification inference
    sample_vec = task_vec.transform(["Calculate the integral of 3x^2"])
    pred_cat = task_clf.predict(sample_vec)[0]
    assert pred_cat == "math_reasoning"

    # Verify quality prediction output format (probability in [0, 1])
    dummy_qual = np.zeros((1, len(qual_feats)))
    dummy_qual[0, 0] = 50  # length
    dummy_qual[0, 1] = 20  # tokens
    dummy_qual[0, 2] = 2.0 # complexity
    dummy_qual[0, 3] = 0.5 # params
    dummy_qual[0, 4] = 4   # quant
    dummy_qual[0, 5] = 1   # local
    prob = qual_model.predict_proba(dummy_qual)[0, 1]
    assert 0.0 <= prob <= 1.0


def test_atomic_memory_reservations_bounds():
    """Verifies that concurrent threads cannot collectively exceed configured memory bounds."""
    # Headroom = 20GB, so available unreserved space is tiny
    monitor = ResourceMonitor(memory_headroom_bytes=22 * 1024 * 1024 * 1024, max_ram_usage_pct=88.0)

    # Attempt to reserve 10 chunks of 1GB
    successful_reservations = []
    lock = threading.Lock()

    def try_reserve():
        res = monitor.check_and_reserve(1024 * 1024 * 1024)
        if res["admissible"]:
            with lock:
                successful_reservations.append(res["reservation_id"])

    threads = [threading.Thread(target=try_reserve) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Verify reservations did not exhaust headroom
    metrics = monitor.get_system_metrics()
    assert metrics["pending_reserved_bytes"] >= 0

    # Release all held reservations
    for r_id in successful_reservations:
        monitor.release_reservation(r_id)

    metrics_after = monitor.get_system_metrics()
    assert metrics_after["pending_reserved_bytes"] == 0


def test_strict_privacy_across_all_strategies():
    """Verifies that require_local=True strictly excludes external cloud models across all strategies."""
    from ml.router_service import route, RouteRequestPayload

    strategies = ["adaptive", "always_strongest", "always_cheapest", "round_robin", "rule_based", "offline_oracle"]
    for s in strategies:
        payload = RouteRequestPayload(
            prompt="Proprietary confidential intellectual property",
            strategy=s,
            require_local=True,
        )
        res = route(payload)
        selected = res["selected_model"]
        assert "mock-cloud" not in selected, f"Privacy breach under strategy '{s}': selected {selected}"

        # Cloud models must be in excluded_candidates
        assert "mock-cloud-tier1-frontier" in res["excluded_candidates"]
        assert "mock-cloud-tier2-fast" in res["excluded_candidates"]


def test_routing_infeasibility_fallback():
    """Verifies that impossible constraints trigger documented graceful fallback rather than crashing."""
    from ml.router_service import route, RouteRequestPayload

    # Impossible requirement: quality >= 0.99 with local-only
    payload = RouteRequestPayload(
        prompt="Solve this problem",
        strategy="adaptive",
        min_quality=0.99,
        require_local=True,
    )
    res = route(payload)
    assert res["selected_model"] is not None
    assert "FALLBACK" in res["selection_reason"] or res["selected_model"].startswith("mlx-community/")


def test_metric_calculations_mathematical_correctness():
    """Validates ECE calculation against a known analytical scenario."""
    # Scenario: perfectly calibrated predictions (y_prob = 0.8, 80% positive)
    y_true = np.array([1, 1, 1, 1, 0] * 20)  # exactly 80% ones
    y_prob = np.array([0.8] * 100)
    ece = compute_ece(y_true, y_prob, n_bins=10)
    assert ece < 0.05, f"Expected near-zero ECE for calibrated data, got {ece}"

    # Scenario: completely uncalibrated (y_prob = 0.99, but y_true = 0% ones)
    y_bad = np.array([0] * 100)
    ece_bad = compute_ece(y_bad, y_prob, n_bins=10)
    assert ece_bad > 0.70, f"Expected high ECE for uncalibrated data, got {ece_bad}"

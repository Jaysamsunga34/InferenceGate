"""
Integration tests for InferenceGate core ML and systems pipeline.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from inference.registry.model_registry import ModelRegistry
from inference.resource_monitor.monitor import ResourceMonitor
from ml.classifiers.task_classifier import train_and_evaluate
from ml.quality_predictor.quality_trainer import train_quality_predictor
from ml.latency_predictor.latency_trainer import train_latency_predictor


def test_model_registry_defaults():
    registry = ModelRegistry()
    models = registry.list_all()
    assert len(models) >= 5

    qwen05 = registry.get("mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    assert qwen05 is not None
    assert qwen05.is_local is True
    assert qwen05.cost_per_1k_input == 0.0

    gpt4o = registry.get("mock-cloud-tier1-frontier")
    assert gpt4o is not None
    assert gpt4o.is_local is False
    assert gpt4o.privacy_compliant is False


def test_resource_monitor_admission():
    monitor = ResourceMonitor(memory_headroom_bytes=1024 * 1024 * 1024, max_ram_usage_pct=90.0)
    metrics = monitor.get_system_metrics()
    assert "available_ram_bytes" in metrics
    assert "ram_percent" in metrics
    assert metrics["total_ram_bytes"] > 0

    # Test reasonable allocation (400MB)
    admission = monitor.check_memory_admission(400 * 1024 * 1024)
    assert admission["admissible"] is True

    # Test absurd allocation (100GB on 24GB machine)
    huge_admission = monitor.check_memory_admission(100 * 1024 * 1024 * 1024)
    assert huge_admission["admissible"] is False


def test_trained_artifacts_exist():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../ml/artifacts"))
    assert os.path.exists(os.path.join(base_dir, "task_classifier.joblib"))
    assert os.path.exists(os.path.join(base_dir, "quality_predictor.joblib"))
    assert os.path.exists(os.path.join(base_dir, "latency_predictor.joblib"))


def test_experiment_results_exist():
    res_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../experiments/results"))
    assert os.path.exists(os.path.join(res_dir, "exp1_routing_strategy_comparison.csv"))
    assert os.path.exists(os.path.join(res_dir, "exp2_quality_cost_pareto.csv"))
    assert os.path.exists(os.path.join(res_dir, "exp3_quantization_comparison.csv"))
    assert os.path.exists(os.path.join(res_dir, "exp4_concurrency_scaling.csv"))
    assert os.path.exists(os.path.join(res_dir, "exp8_latency_prediction_residuals.csv"))
    assert os.path.exists(os.path.join(res_dir, "exp9_ablation_study.csv"))

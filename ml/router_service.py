"""
ML Router Service for InferenceGate.
Implements constraint-aware adaptive model routing powered by:
- Trained task classification model
- Calibrated model quality predictor
- Gradient boosted inference latency predictor
- Unified memory admission checker
Enforces hard constraints (privacy, budget, memory) and soft constraints (latency, quality).
Provides 6 interchangeable routing policies plus an offline oracle baseline.
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from inference.registry.model_registry import ModelRegistry, ModelSpec
from inference.resource_monitor.monitor import ResourceMonitor

ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "artifacts"))

# Load trained ML models
task_clf_path = os.path.join(ARTIFACTS_DIR, "task_classifier.joblib")
task_vec_path = os.path.join(ARTIFACTS_DIR, "task_vectorizer.joblib")
quality_model_path = os.path.join(ARTIFACTS_DIR, "quality_predictor.joblib")
quality_feats_path = os.path.join(ARTIFACTS_DIR, "quality_features.json")
latency_model_path = os.path.join(ARTIFACTS_DIR, "latency_predictor.joblib")
latency_feats_path = os.path.join(ARTIFACTS_DIR, "latency_features.json")

task_classifier = joblib.load(task_clf_path) if os.path.exists(task_clf_path) else None
task_vectorizer = joblib.load(task_vec_path) if os.path.exists(task_vec_path) else None
quality_model = joblib.load(quality_model_path) if os.path.exists(quality_model_path) else None
latency_model = joblib.load(latency_model_path) if os.path.exists(latency_model_path) else None

with open(quality_feats_path) as f:
    quality_feature_cols = json.load(f)
with open(latency_feats_path) as f:
    latency_feature_cols = json.load(f)

registry = ModelRegistry()
resource_monitor = ResourceMonitor()

CATEGORIES = ["math_reasoning", "coding", "question_answering", "summarization", "classification", "general"]

app = FastAPI(title="InferenceGate Adaptive Router Service")

# Round-robin counter
_rr_counter = 0


class RouteRequestPayload(BaseModel):
    prompt: str
    max_tokens: int = Field(default=128)
    strategy: str = Field(default="adaptive")  # "adaptive", "always_strongest", "always_cheapest", "round_robin", "rule_based", "learned_quality", "offline_oracle"
    max_budget_usd: float = Field(default=0.0)
    target_latency_ms: float = Field(default=0.0)
    min_quality: float = Field(default=0.0)
    require_local: bool = Field(default=False)
    candidate_models: Optional[List[str]] = None
    queue_depth: int = Field(default=0)


def classify_prompt(prompt: str) -> str:
    if task_classifier and task_vectorizer:
        vec = task_vectorizer.transform([prompt])
        return str(task_classifier.predict(vec)[0])
    return "general"


def predict_quality(prompt: str, task_category: str, spec: ModelSpec) -> float:
    if quality_model is None:
        return spec.quality_score

    feat = {
        "prompt_length": len(prompt),
        "estimated_tokens": len(prompt) // 4 + 10,
        "complexity_score": 2.0,
        "model_params_b": spec.parameters_billion,
        "model_quant_bits": 8 if spec.quantization == "8bit" else (4 if spec.quantization == "4bit" else 16),
        "model_is_local": 1 if spec.is_local else 0,
    }
    for c in CATEGORIES:
        feat[f"cat_{c}"] = 1 if task_category == c else 0

    df = pd.DataFrame([feat])[quality_feature_cols]
    prob = quality_model.predict_proba(df)[0, 1]
    return float(round(prob, 4))


def predict_latency(prompt: str, max_tokens: int, spec: ModelSpec, queue_depth: int) -> float:
    if latency_model is None:
        return spec.typical_latency_ms

    quant_val = 8 if spec.quantization == "8bit" else (4 if spec.quantization == "4bit" else 16)
    feat = {
        "model_params_b": spec.parameters_billion,
        "model_quant_bits": quant_val,
        "model_is_local": 1 if spec.is_local else 0,
        "is_resident": 1 if spec.loaded else 0,
        "input_tokens": len(prompt) // 4 + 10,
        "output_tokens": max_tokens,
        "queue_depth": queue_depth,
    }
    df = pd.DataFrame([feat])[latency_feature_cols]
    lat = latency_model.predict(df)[0]
    return float(round(max(15.0, lat), 2))


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": {
            "task_classifier": task_classifier is not None,
            "quality_predictor": quality_model is not None,
            "latency_predictor": latency_model is not None,
        }
    }


@app.post("/v1/classify")
def api_classify(payload: Dict[str, str]):
    prompt = payload.get("prompt", "")
    cat = classify_prompt(prompt)
    return {"category": cat}


@app.post("/v1/route")
def route(req: RouteRequestPayload):
    global _rr_counter

    task_category = classify_prompt(req.Prompt if hasattr(req, "Prompt") else req.prompt)
    all_models = registry.list_all()

    # Filter to requested candidates if specified
    if req.candidate_models:
        all_models = [m for m in all_models if m.model_id in req.candidate_models or m.display_name in req.candidate_models]

    system_metrics = resource_monitor.get_system_metrics()
    avail_ram_mb = max(0, (system_metrics["available_ram_bytes"] - system_metrics.get("pending_reserved_bytes", 0)) // (1024 * 1024))

    assessments = {}
    excluded = {}

    for spec in all_models:
        q_pred = predict_quality(req.prompt, task_category, spec)
        lat_pred = predict_latency(req.prompt, req.max_tokens, spec, req.queue_depth)

        # Estimated cost: (input + output) * rate
        input_tokens = len(req.prompt) // 4 + 10
        cost = ((input_tokens / 1000.0) * spec.cost_per_1k_input) + ((req.max_tokens / 1000.0) * spec.cost_per_1k_output)

        is_feasible = True
        reasons = []

        # HARD CONSTRAINT 1: Privacy Compliance
        if req.require_local and not spec.privacy_compliant:
            is_feasible = False
            reasons.append("Privacy violation: request mandates strictly local execution (cloud excluded)")

        # HARD CONSTRAINT 2: Maximum Permitted Cost
        if req.max_budget_usd > 0 and cost > req.max_budget_usd:
            is_feasible = False
            reasons.append(f"Budget exceeded: estimated cost ${cost:.5f} > ${req.max_budget_usd:.5f}")

        # HARD CONSTRAINT 3: Minimum Predicted Quality
        if req.min_quality > 0 and q_pred < req.min_quality:
            is_feasible = False
            reasons.append(f"Quality threshold failed: predicted {q_pred:.2f} < minimum {req.min_quality:.2f}")

        # HARD CONSTRAINT 4: Unified Memory Headroom
        if spec.is_local and not spec.loaded:
            if (spec.memory_footprint_mb + 1024) > avail_ram_mb:
                is_feasible = False
                reasons.append(f"Memory admission denied: requires {spec.memory_footprint_mb}MB, only {avail_ram_mb}MB available")

        # HARD CONSTRAINT 5: Provider Health
        if not spec.is_available:
            is_feasible = False
            reasons.append("Provider unavailable: circuit breaker open due to consecutive failures")

        if not is_feasible:
            excluded[spec.model_id] = reasons

        # Compute constrained utility:
        # Utility = 1.0 * Quality - 0.4 * NormCost - 0.25 * NormLatency - 0.15 * NormMemory
        norm_cost = cost / 0.010
        norm_lat = lat_pred / 500.0
        norm_mem = (spec.memory_footprint_mb / 2000.0) if spec.is_local else 0.0

        utility = (1.0 * q_pred) - (0.40 * norm_cost) - (0.25 * norm_lat) - (0.15 * norm_mem)

        assessments[spec.model_id] = {
            "model_id": spec.model_id,
            "display_name": spec.display_name,
            "predicted_quality": round(q_pred, 4),
            "predicted_latency_ms": round(lat_pred, 2),
            "estimated_cost_usd": round(cost, 6),
            "estimated_memory_mb": spec.memory_footprint_mb,
            "is_local": spec.is_local,
            "is_feasible": is_feasible,
            "exclusion_reasons": reasons,
            "utility_score": round(utility, 4),
        }

    # Select model based on requested strategy
    feasible_candidates = [m for m in all_models if assessments[m.model_id]["is_feasible"]]
    if not feasible_candidates:
        # If all excluded, fallback to safest local model
        feasible_candidates = [m for m in all_models if m.is_local]
        selection_reason = "FALLBACK: all candidates violated hard constraints; defaulted to minimal local model"
        selected = feasible_candidates[0]
    else:
        strategy = req.strategy.lower()
        if strategy == "always_strongest":
            selected = max(feasible_candidates, key=lambda m: (m.quality_score, m.parameters_billion))
            selection_reason = f"Always strongest policy: selected highest-tier model ({selected.display_name}, base quality {selected.quality_score:.2f})"

        elif strategy == "always_cheapest":
            selected = min(feasible_candidates, key=lambda m: assessments[m.model_id]["estimated_cost_usd"])
            selection_reason = f"Always cheapest policy: selected model with minimum cost (${assessments[selected.model_id]['estimated_cost_usd']:.5f})"

        elif strategy == "round_robin":
            _rr_counter += 1
            idx = (_rr_counter - 1) % len(feasible_candidates)
            selected = feasible_candidates[idx]
            selection_reason = f"Round robin rotation (index {idx + 1}/{len(feasible_candidates)})"

        elif strategy == "rule_based":
            if task_category in ["math_reasoning", "coding"]:
                # High complexity -> select 1.5B or cloud
                cands = [m for m in feasible_candidates if m.parameters_billion >= 1.5]
                selected = cands[0] if cands else feasible_candidates[-1]
                selection_reason = f"Static rule: complex task '{task_category}' dispatched to >=1.5B model"
            else:
                # Low complexity -> select 0.5B
                cands = [m for m in feasible_candidates if m.parameters_billion <= 0.5]
                selected = cands[0] if cands else feasible_candidates[0]
                selection_reason = f"Static rule: routine task '{task_category}' dispatched to <=0.5B model"

        elif strategy == "learned_quality":
            selected = max(feasible_candidates, key=lambda m: assessments[m.model_id]["predicted_quality"])
            selection_reason = f"Learned quality routing: predicted task success {assessments[selected.model_id]['predicted_quality']:.2f}"

        elif strategy == "offline_oracle":
            # Upper bound research baseline: picks candidate with highest quality that satisfies constraints
            selected = max(feasible_candidates, key=lambda m: (assessments[m.model_id]["predicted_quality"], -assessments[m.model_id]["estimated_cost_usd"]))
            selection_reason = "Offline Oracle Research Baseline (Upper-bound theoretical optimum)"

        else:  # "adaptive" (default)
            selected = max(feasible_candidates, key=lambda m: assessments[m.model_id]["utility_score"])
            best_u = assessments[selected.model_id]["utility_score"]
            selection_reason = f"Constraint-aware adaptive utility maximization (U={best_u:.3f}, task='{task_category}')"

    chosen_info = assessments[selected.model_id]

    return {
        "selected_model": selected.model_id,
        "strategy_used": req.strategy,
        "selection_reason": selection_reason,
        "predicted_latency_ms": chosen_info["predicted_latency_ms"],
        "predicted_quality": chosen_info["predicted_quality"],
        "estimated_cost_usd": chosen_info["estimated_cost_usd"],
        "candidate_assessments": assessments,
        "excluded_candidates": excluded,
        "task_classification": task_category,
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("ROUTER_PORT", 8082))
    uvicorn.run("ml.router_service:app", host="127.0.0.1", port=port, log_level="info")

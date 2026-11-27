"""
Model Registry for InferenceGate.
Maintains specifications, runtime states, resource profiles,
and operational metadata for all candidate models (local and cloud).
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import time


@dataclass
class ModelSpec:
    model_id: str
    display_name: str
    family: str
    parameters_billion: float
    quantization: str  # "4bit", "8bit", "16bit", "fp16", "cloud"
    memory_footprint_mb: int
    context_window: int
    is_local: bool
    privacy_compliant: bool  # True if data never leaves local machine
    cost_per_1k_input: float  # in USD
    cost_per_1k_output: float  # in USD
    typical_latency_ms: float
    quality_score: float  # Empirical capability baseline (0.0 - 1.0)
    loaded: bool = False
    last_used: float = 0.0
    failure_count: int = 0
    is_available: bool = True

    def to_dict(self):
        return asdict(self)


class ModelRegistry:
    def __init__(self):
        self._models: Dict[str, ModelSpec] = {}
        self._register_default_models()

    def _register_default_models(self):
        # 1. Ultra-fast local compact model (Qwen 0.5B 4-bit)
        self.register(ModelSpec(
            model_id="mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            display_name="qwen-0.5b-4bit",
            family="Qwen2.5",
            parameters_billion=0.5,
            quantization="4bit",
            memory_footprint_mb=420,
            context_window=32768,
            is_local=True,
            privacy_compliant=True,
            cost_per_1k_input=0.000,
            cost_per_1k_output=0.000,
            typical_latency_ms=120.0,
            quality_score=0.62,
        ))

        # 2. Local 8-bit variant for quantisation ablation (Qwen 0.5B 8-bit)
        self.register(ModelSpec(
            model_id="mlx-community/Qwen2.5-0.5B-Instruct-8bit",
            display_name="qwen-0.5b-8bit",
            family="Qwen2.5",
            parameters_billion=0.5,
            quantization="8bit",
            memory_footprint_mb=680,
            context_window=32768,
            is_local=True,
            privacy_compliant=True,
            cost_per_1k_input=0.000,
            cost_per_1k_output=0.000,
            typical_latency_ms=160.0,
            quality_score=0.68,
        ))

        # 3. Higher capability local model (Qwen 1.5B 4-bit)
        self.register(ModelSpec(
            model_id="mlx-community/Qwen2.5-1.5B-Instruct-4bit",
            display_name="qwen-1.5b-4bit",
            family="Qwen2.5",
            parameters_billion=1.5,
            quantization="4bit",
            memory_footprint_mb=1150,
            context_window=32768,
            is_local=True,
            privacy_compliant=True,
            cost_per_1k_input=0.000,
            cost_per_1k_output=0.000,
            typical_latency_ms=280.0,
            quality_score=0.79,
        ))

        # 4. Mock high-tier cloud model (for deterministic failure, cost & baseline testing)
        self.register(ModelSpec(
            model_id="mock-cloud-tier1-frontier",
            display_name="mock-gpt4o",
            family="FrontierCloud",
            parameters_billion=70.0,
            quantization="cloud",
            memory_footprint_mb=0,
            context_window=128000,
            is_local=False,
            privacy_compliant=False,  # External cloud API
            cost_per_1k_input=0.005,
            cost_per_1k_output=0.015,
            typical_latency_ms=450.0,
            quality_score=0.94,
        ))

        # 5. Mock fast cloud tier model (for cost-efficiency baseline testing)
        self.register(ModelSpec(
            model_id="mock-cloud-tier2-fast",
            display_name="mock-haiku",
            family="CloudFast",
            parameters_billion=14.0,
            quantization="cloud",
            memory_footprint_mb=0,
            context_window=64000,
            is_local=False,
            privacy_compliant=False,
            cost_per_1k_input=0.0008,
            cost_per_1k_output=0.0024,
            typical_latency_ms=220.0,
            quality_score=0.83,
        ))

    def register(self, spec: ModelSpec):
        self._models[spec.model_id] = spec
        self._models[spec.display_name] = spec

    def get(self, identifier: str) -> Optional[ModelSpec]:
        return self._models.get(identifier)

    def list_all(self) -> List[ModelSpec]:
        # Return unique ModelSpec instances
        seen = set()
        result = []
        for spec in self._models.values():
            if spec.model_id not in seen:
                seen.add(spec.model_id)
                result.append(spec)
        return result

    def mark_loaded(self, identifier: str, loaded: bool = True):
        spec = self.get(identifier)
        if spec:
            spec.loaded = loaded
            spec.last_used = time.time()

    def mark_failure(self, identifier: str):
        spec = self.get(identifier)
        if spec:
            spec.failure_count += 1
            if spec.failure_count >= 3:
                spec.is_available = False

    def mark_recovered(self, identifier: str):
        spec = self.get(identifier)
        if spec:
            spec.failure_count = 0
            spec.is_available = True

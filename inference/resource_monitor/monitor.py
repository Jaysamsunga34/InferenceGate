"""
Resource Monitor for InferenceGate.
Monitors system unified memory, Metal GPU cache/active allocations,
CPU utilization, and validates admission constraints before loading or serving.
"""

import os
import psutil
from typing import Dict, Any, Optional

try:
    import mlx.core as mx
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False


class ResourceMonitor:
    def __init__(self, memory_headroom_bytes: int = 1024 * 1024 * 1024, max_ram_usage_pct: float = 88.0):
        self.memory_headroom_bytes = memory_headroom_bytes
        self.max_ram_usage_pct = max_ram_usage_pct

    def get_system_metrics(self) -> Dict[str, Any]:
        """Returns unified memory, swap, and CPU status."""
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        cpu_pct = psutil.cpu_percent(interval=None)

        metal_metrics = {
            "metal_available": MLX_AVAILABLE,
            "active_memory_bytes": 0,
            "peak_memory_bytes": 0,
            "cache_memory_bytes": 0,
        }

        if MLX_AVAILABLE:
            try:
                # MLX 0.30+ uses mx.get_*_memory; fallback to mx.metal.get_*_memory
                get_active = getattr(mx, "get_active_memory", getattr(mx.metal, "get_active_memory", None))
                get_peak = getattr(mx, "get_peak_memory", getattr(mx.metal, "get_peak_memory", None))
                get_cache = getattr(mx, "get_cache_memory", getattr(mx.metal, "get_cache_memory", None))
                
                if get_active:
                    metal_metrics["active_memory_bytes"] = get_active()
                if get_peak:
                    metal_metrics["peak_memory_bytes"] = get_peak()
                if get_cache:
                    metal_metrics["cache_memory_bytes"] = get_cache()
            except Exception:
                pass

        return {
            "total_ram_bytes": vm.total,
            "available_ram_bytes": vm.available,
            "used_ram_bytes": vm.used,
            "ram_percent": vm.percent,
            "swap_total_bytes": swap.total,
            "swap_used_bytes": swap.used,
            "swap_percent": swap.percent,
            "cpu_percent": cpu_pct,
            "metal": metal_metrics,
        }

    def check_memory_admission(self, required_memory_bytes: int) -> Dict[str, Any]:
        """
        Determines whether loading a model or processing a batch will exceed safe memory bounds.
        Guarantees that a safety headroom buffer is preserved to prevent macOS swap thrashing.
        """
        metrics = self.get_system_metrics()
        avail = metrics["available_ram_bytes"]
        
        # Must retain safety buffer
        admissible = (avail - required_memory_bytes) >= self.memory_headroom_bytes
        usage_after_pct = ((metrics["used_ram_bytes"] + required_memory_bytes) / metrics["total_ram_bytes"]) * 100.0

        if usage_after_pct > self.max_ram_usage_pct:
            admissible = False

        return {
            "admissible": admissible,
            "available_ram_bytes": avail,
            "required_memory_bytes": required_memory_bytes,
            "headroom_bytes": self.memory_headroom_bytes,
            "projected_usage_pct": round(usage_after_pct, 2),
            "reason": "OK" if admissible else f"Insufficient unified memory: projected {usage_after_pct:.1f}% > limit {self.max_ram_usage_pct}% or headroom violated",
        }

    def clear_metal_cache(self) -> None:
        """Frees unused Metal GPU cached buffers."""
        if MLX_AVAILABLE:
            try:
                mx.metal.clear_cache()
            except Exception:
                pass

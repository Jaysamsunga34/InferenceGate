"""
Resource Monitor for InferenceGate.
Monitors system unified memory, Metal GPU cache/active allocations,
CPU utilization, and validates admission constraints before loading or serving.
"""

import os
import psutil
import threading
import uuid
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
        self._lock = threading.RLock()
        self._active_reservations: Dict[str, int] = {}  # res_id -> bytes
        self._total_reserved_bytes: int = 0

    def get_system_metrics(self) -> Dict[str, Any]:
        """Returns unified memory, swap, CPU status, and active reservations."""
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

        with self._lock:
            pending_res = self._total_reserved_bytes
            num_res = len(self._active_reservations)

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
            "pending_reserved_bytes": pending_res,
            "active_reservations_count": num_res,
        }

    def check_and_reserve(self, required_memory_bytes: int) -> Dict[str, Any]:
        """
        Atomically validates memory headroom AND reserves bytes.
        Guarantees concurrent requests cannot independently pass and collectively exhaust memory.
        """
        with self._lock:
            metrics = self.get_system_metrics()
            avail = metrics["available_ram_bytes"] - self._total_reserved_bytes
            admissible = (avail - required_memory_bytes) >= self.memory_headroom_bytes

            usage_after_pct = ((metrics["used_ram_bytes"] + self._total_reserved_bytes + required_memory_bytes) / metrics["total_ram_bytes"]) * 100.0
            if usage_after_pct > self.max_ram_usage_pct:
                admissible = False

            if admissible:
                res_id = str(uuid.uuid4())
                self._active_reservations[res_id] = required_memory_bytes
                self._total_reserved_bytes += required_memory_bytes
                return {
                    "admissible": True,
                    "reservation_id": res_id,
                    "available_after_res": avail - required_memory_bytes,
                    "projected_usage_pct": round(usage_after_pct, 2),
                    "reason": "OK",
                }
            if not admissible:
                return {
                    "admissible": False,
                    "reservation_id": None,
                    "available_after_res": avail,
                    "projected_usage_pct": round(usage_after_pct, 2),
                    "reason": f"Atomic admission denied: requires {required_memory_bytes // (1024*1024)}MB, available unreserved {avail // (1024*1024)}MB (Headroom: {self.memory_headroom_bytes // (1024*1024)}MB)",
                }

    def check_memory_admission(self, required_memory_bytes: int) -> Dict[str, Any]:
        """Non-reserving read-only check for backwards compatibility."""
        with self._lock:
            metrics = self.get_system_metrics()
            avail = metrics["available_ram_bytes"] - self._total_reserved_bytes
            admissible = (avail - required_memory_bytes) >= self.memory_headroom_bytes
            usage_after_pct = ((metrics["used_ram_bytes"] + self._total_reserved_bytes + required_memory_bytes) / metrics["total_ram_bytes"]) * 100.0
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

    def release_reservation(self, res_id: Optional[str]) -> None:
        """Atomically releases a previously held memory reservation."""
        if not res_id:
            return
        with self._lock:
            if res_id in self._active_reservations:
                self._total_reserved_bytes -= self._active_reservations.pop(res_id)

    def clear_metal_cache(self) -> None:
        """Frees unused Metal GPU cached buffers."""
        if MLX_AVAILABLE:
            try:
                mx.metal.clear_cache()
            except Exception:
                pass

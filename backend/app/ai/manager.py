"""GPU-aware model cache.

The RTX 4070 (12 GB) is shared between the vision models (this process) and the
LLM served by Ollama (another process, ~6-7 GB for qwen3-vl:8b Q4_K_M). The
manager therefore keeps vision models under ``vision_gpu_budget_mb``, evicts the
least recently used model when a new one does not fit, and falls back to CPU
(recording a warning) when the card does not have enough free memory.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field

import httpx
import torch

from app.core.config import get_settings

log = logging.getLogger("medvision.models")
SAFETY_MARGIN_MB = 768


@dataclass
class Loaded:
    model: object
    device: str
    vram_mb: float
    last_used: float = field(default_factory=time.time)
    offloaded: bool = (
        False  # parked in CPU RAM while idle; moved back to the GPU on next use (no disk reload)
    )


class ModelManager:
    def __init__(self) -> None:
        self._models: OrderedDict[str, Loaded] = OrderedDict()
        self._lock = threading.RLock()
        s = get_settings()
        if s.device == "cpu" or not torch.cuda.is_available():
            self.preferred = "cpu"
        else:
            self.preferred = "cuda"
        self.budget_mb = s.vision_gpu_budget_mb

    # ------------------------------------------------------------------ state
    def loaded(self) -> list[dict]:
        return [
            {"model_id": k, "device": v.device, "vram_mb": round(v.vram_mb, 1), "last_used": v.last_used}
            for k, v in self._models.items()
        ]

    def _gpu_used_by_us(self) -> float:
        return sum(v.vram_mb for v in self._models.values() if v.device == "cuda")

    def _evict_one(self) -> bool:
        """Free the least recently used GPU model: modules are parked in CPU RAM, other wrappers are dropped."""
        for key, entry in self._models.items():
            if entry.device == "cuda":
                log.info("evicting %s (%.0f MB) from the GPU", key, entry.vram_mb)
                if isinstance(entry.model, torch.nn.Module):
                    entry.model.to("cpu")
                    entry.device, entry.offloaded = "cpu", True
                else:
                    del self._models[key]
                gc.collect()
                torch.cuda.empty_cache()
                return True
        return False

    def _free_mb(self) -> float:
        free, _ = torch.cuda.mem_get_info()
        return free / 2**20

    def _make_room(self, model_id: str, estimate_mb: float, warnings: list[str]) -> bool:
        """Evict least-recently-used models (within the vision budget, then for free memory) and, as a last resort,
        ask the idle LLM to yield. True if the model fits on the GPU afterwards."""
        while self._gpu_used_by_us() + estimate_mb > self.budget_mb and self._evict_one():
            pass
        while self._free_mb() < estimate_mb + SAFETY_MARGIN_MB and self._evict_one():
            pass
        if self._free_mb() < estimate_mb + SAFETY_MARGIN_MB and self.reclaim_from_llm(
            estimate_mb + SAFETY_MARGIN_MB
        ):
            warnings.append(f"{model_id}: the LLM was unloaded from the GPU to run this model.")
        if self._free_mb() < estimate_mb + SAFETY_MARGIN_MB:
            warnings.append(
                f"{model_id}: insufficient free GPU memory ({self._free_mb():.0f} MB); ran on CPU."
            )
            return False
        return True

    def offload_idle(self, idle_s: float) -> int:
        """Free the card while the worker is idle: GPU models unused for ``idle_s`` move to CPU RAM (moving back takes
        milliseconds instead of a disk reload); wrappers that manage their own device are evicted instead."""
        n = 0
        with self._lock:
            now = time.time()
            for key, e in list(self._models.items()):
                if e.device != "cuda" or now - e.last_used < idle_s:
                    continue
                if isinstance(e.model, torch.nn.Module):
                    e.model.to("cpu")
                    e.device, e.offloaded = "cpu", True
                else:
                    del self._models[key]
                n += 1
            if n:
                gc.collect()
                torch.cuda.empty_cache()
                log.info("idle: released %d model(s) from the GPU", n)
        return n

    def reclaim_from_llm(self, needed_mb: float) -> bool:
        """Time-share the card: ask Ollama to unload its model when no LLM job is running.
        Ollama reloads it transparently (a few seconds) on the next LLM request."""
        from app.services import jobs

        s = get_settings()
        if s.is_test or jobs.llm_busy():
            return False
        try:
            httpx.post(
                f"{s.ollama_url}/api/generate", json={"model": s.llm_model, "keep_alive": 0}, timeout=10
            )
        except httpx.HTTPError:
            return False
        for _ in range(20):
            if self._free_mb() >= needed_mb:
                log.info("unloaded LLM from GPU to make room (%.0f MB free)", self._free_mb())
                return True
            time.sleep(0.25)
        return False

    # ------------------------------------------------------------------ API
    def get(
        self, model_id: str, loader: Callable[[str], object], estimate_mb: float, force_cpu: bool = False
    ) -> tuple[object, str, list[str]]:
        """Return (model, device, warnings). ``loader(device)`` must build the model on that device."""
        warnings: list[str] = []
        with self._lock:
            if force_cpu and model_id in self._models and self._models[model_id].device == "cuda":
                del self._models[model_id]
                gc.collect()
                torch.cuda.empty_cache()
            cached = self._models.get(model_id)
            if cached is not None and cached.offloaded and self.preferred == "cuda" and not force_cpu:
                self._models.pop(model_id)
                if self._make_room(model_id, cached.vram_mb or estimate_mb, warnings):
                    cached.model.to("cuda")
                    cached.device, cached.offloaded = "cuda", False
                cached.last_used = time.time()
                self._models[model_id] = cached
                return cached.model, cached.device, warnings
            if (
                cached is not None
                and cached.device == "cpu"
                and self.preferred == "cuda"
                and not force_cpu
                and self._free_mb() >= estimate_mb + SAFETY_MARGIN_MB
            ):
                # a previous CPU fallback; the GPU has room again, so reload there
                del self._models[model_id]
                gc.collect()
            if model_id in self._models:
                entry = self._models.pop(model_id)
                entry.last_used = time.time()
                self._models[model_id] = entry
                return entry.model, entry.device, warnings

            device = "cpu" if force_cpu else self.preferred
            if device == "cuda" and not self._make_room(model_id, estimate_mb, warnings):
                device = "cpu"
            before = torch.cuda.memory_allocated() if device == "cuda" else 0
            model = loader(device)
            used = (torch.cuda.memory_allocated() - before) / 2**20 if device == "cuda" else 0.0
            self._models[model_id] = Loaded(model, device, max(used, 0.0))
            log.info("loaded %s on %s (%.0f MB)", model_id, device, used)
            return model, device, warnings

    def unload_all(self) -> None:
        with self._lock:
            self._models.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def run_with_oom_fallback(fn: Callable[[bool], object]) -> tuple[object, list[str]]:
    """Run ``fn(force_cpu)``; on CUDA OOM free the cache and retry, then fall back to CPU."""
    mgr = get_manager()
    for attempt in range(2):
        try:
            return fn(False), [] if attempt == 0 else [
                "GPU memory was exhausted once; retried after eviction."
            ]
        except torch.cuda.OutOfMemoryError:
            log.warning("CUDA OOM (attempt %d); evicting models and asking the LLM to yield", attempt + 1)
            mgr.unload_all()
            mgr.reclaim_from_llm(0)
    return fn(True), ["GPU memory insufficient for this input; inference ran on CPU (slower)."]


@contextmanager
def track_inference(device: str):
    """Measure wall time and peak VRAM of one inference call."""
    stats = {"runtime_ms": 0.0, "peak_vram_mb": None}
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        if device == "cuda":
            torch.cuda.synchronize()
            stats["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        stats["runtime_ms"] = round((time.perf_counter() - t0) * 1000, 1)


_manager: ModelManager | None = None


def get_manager() -> ModelManager:
    global _manager
    if _manager is None:
        _manager = ModelManager()
    return _manager

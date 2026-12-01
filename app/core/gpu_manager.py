"""Centralized VRAM-safe GPU Model Coordinator.

Ensures only ONE heavy neural model (QwenCleo-ASR, Whisper large-v3, or Qwen2.5-3B LLM)
occupies CUDA VRAM at any instant on consumer GPUs (e.g., 6 GB RTX 4050), eliminating
CUDA Out-Of-Memory errors during back-to-back STT -> Concept Map / Chapters / Quiz jobs.
"""

from __future__ import annotations

import gc
import logging
import sys
import threading
from contextlib import contextmanager
from typing import Callable, Iterator

logger = logging.getLogger(__name__)


class GpuCoordinator:
    """Thread-safe mutual exclusion & automatic eviction coordinator for GPU models."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_owner: str | None = None
        self._releasers: dict[str, Callable[[], bool | None]] = {}

    @property
    def active_owner(self) -> str | None:
        return self._active_owner

    def register(self, owner_name: str, release_callback: Callable[[], bool | None]) -> None:
        with self._lock:
            self._releasers[owner_name] = release_callback

    def mark_active(self, owner_name: str) -> None:
        with self._lock:
            self._active_owner = owner_name

    def mark_released(self, owner_name: str) -> None:
        with self._lock:
            if self._active_owner == owner_name:
                self._active_owner = None

    def evict_others(self, target_owner: str) -> None:
        """Always evict any resident GPU models belonging to other engines and reclaim CUDA cache."""
        with self._lock:
            evicted_any = False
            for name, releaser in list(self._releasers.items()):
                if name == target_owner:
                    continue
                try:
                    did_release = releaser()
                    if did_release is not False:
                        evicted_any = True
                except Exception as exc:
                    logger.warning("Failed to release GPU engine '%s': %s", name, exc)

            if evicted_any or (self._active_owner and self._active_owner != target_owner):
                self._flush_cuda_cache()

            self._active_owner = target_owner

    @contextmanager
    def acquire(self, owner_name: str) -> Iterator[None]:
        """Serialize GPU usage across STT and LLM engines and deterministically evict competing models."""
        with self._lock:
            if self._active_owner != owner_name:
                logger.info(
                    "GPU coordinator acquiring VRAM ownership for '%s' (previous='%s')",
                    owner_name,
                    self._active_owner,
                )
            # Always invoke other engines' release hooks (O(1) no-op if already unloaded)
            # so startup-warmed models are guaranteed to be evicted cleanly.
            self.evict_others(owner_name)
            yield
            self._active_owner = owner_name

    @staticmethod
    def _flush_cuda_cache() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    @staticmethod
    def vram_snapshot() -> dict[str, int] | None:
        if "torch" not in sys.modules:
            return None
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            free_b, total_b = torch.cuda.mem_get_info(0)
            alloc_b = torch.cuda.memory_allocated(0)
            return {
                "total_mib": int(total_b // (1024 * 1024)),
                "free_mib": int(free_b // (1024 * 1024)),
                "allocated_mib": int(alloc_b // (1024 * 1024)),
            }
        except Exception:
            return None


_coordinator: GpuCoordinator | None = None
_coordinator_lock = threading.Lock()


def get_gpu_coordinator() -> GpuCoordinator:
    global _coordinator
    if _coordinator is None:
        with _coordinator_lock:
            if _coordinator is None:
                _coordinator = GpuCoordinator()
    return _coordinator

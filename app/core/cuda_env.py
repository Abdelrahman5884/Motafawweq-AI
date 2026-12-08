"""Windows CUDA/cuDNN DLL path registration and compute device auto-detection.

Must be invoked before importing ``ctranslate2`` or ``faster_whisper`` on Windows
when ``nvidia-cublas-cu12`` and ``nvidia-cudnn-cu12`` are installed inside a virtualenv.
"""

from __future__ import annotations

import logging
import os
import site
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_DLL_HANDLES: list[object] = []
_CUDA_ENV_INITIALIZED = False


def configure_runtime_paths(hf_home: str | None = None, temp_dir: str | None = None) -> None:
    """Register HuggingFace cache, temp directory, and Windows NVIDIA CUDA DLL paths."""
    global _CUDA_ENV_INITIALIZED

    if hf_home:
        Path(hf_home).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", hf_home)
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(hf_home) / "hub"))

    if temp_dir:
        Path(temp_dir).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TEMP", temp_dir)
        os.environ.setdefault("TMP", temp_dir)

    # Silence harmless Windows symlink warning & avoid WinError 1314 when Developer Mode is off
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if os.name == "nt":
        try:
            import huggingface_hub.file_download as _hf_fd

            _hf_fd.are_symlinks_supported = lambda cache_dir=None: False
        except Exception:
            pass

    if _CUDA_ENV_INITIALIZED or os.name != "nt":
        _CUDA_ENV_INITIALIZED = True
        return

    candidate_roots: list[Path] = []
    try:
        candidate_roots.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass

    candidate_roots.append(Path(sys.prefix) / "Lib" / "site-packages")

    nvidia_subdirs = ("cublas", "cudnn", "cuda_runtime", "cufft", "curand")
    registered: list[str] = []
    seen: set[str] = set()

    for root in candidate_roots:
        for sub in nvidia_subdirs:
            bin_dir = root / "nvidia" / sub / "bin"
            resolved = str(bin_dir.resolve()) if bin_dir.is_dir() else ""
            if resolved and resolved not in seen:
                seen.add(resolved)
                try:
                    handle = os.add_dll_directory(resolved)
                    _DLL_HANDLES.append(handle)
                    registered.append(resolved)
                except OSError as exc:
                    logger.warning("Failed to add DLL directory %s: %s", resolved, exc)

    if registered:
        existing_path = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(registered) + (os.pathsep + existing_path if existing_path else "")
        logger.info("Registered Windows NVIDIA DLL directories: %s", registered)

    _CUDA_ENV_INITIALIZED = True


def query_gpu_name() -> str | None:
    """Return the first NVIDIA GPU model name if ``nvidia-smi`` is available."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        return output.splitlines()[0].strip() if output else None
    except Exception:
        return None


def detect_compute_device(
    preferred_device: str = "auto",
    preferred_compute_type: str = "int8_float16",
) -> tuple[str, str, str | None]:
    """Resolve optimal (device, compute_type, gpu_name) with safe CPU fallback."""
    configure_runtime_paths()

    gpu_name = query_gpu_name()
    try:
        import ctranslate2
    except ImportError:
        return "cpu", "int8", gpu_name

    cuda_available = False
    try:
        cuda_available = ctranslate2.get_cuda_device_count() > 0
    except Exception as exc:
        logger.warning("CUDA device check failed, falling back to CPU: %s", exc)

    want_cuda = preferred_device in ("auto", "cuda") and cuda_available
    if want_cuda:
        try:
            supported = set(ctranslate2.get_supported_compute_types("cuda"))
            for candidate in (preferred_compute_type, "int8_float16", "float16", "int8", "float32"):
                if candidate in supported:
                    return "cuda", candidate, gpu_name
        except Exception as exc:
            logger.warning("CUDA compute type detection failed, falling back to CPU: %s", exc)

    # CPU fallback
    try:
        cpu_supported = set(ctranslate2.get_supported_compute_types("cpu"))
        for candidate in ("int8", "float32"):
            if candidate in cpu_supported:
                return "cpu", candidate, gpu_name
    except Exception:
        pass

    return "cpu", "int8", gpu_name

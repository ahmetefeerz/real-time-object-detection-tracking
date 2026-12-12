"""Hardware discovery and device/model selection. Never assumes CUDA exists."""

from __future__ import annotations

import os
import platform
from typing import Any

import psutil

from .config import ConfigError

# Model sizes chosen per device class; see docs/PERFORMANCE.md for the measured trade-off.
DEFAULT_MODEL_BY_DEVICE = {"cuda": "yolo26s.pt", "mps": "yolo26n.pt", "cpu": "yolo26n.pt"}


def _torch():
    import torch

    return torch


def cuda_available() -> bool:
    try:
        return bool(_torch().cuda.is_available())
    except Exception:  # torch missing or broken CUDA runtime
        return False


def resolve_device(requested: str) -> str:
    """Map ``auto``/``cuda``/``cuda:N``/``cpu``/``mps`` to a concrete, available device string."""
    req = requested.strip().lower()
    if req == "auto":
        if cuda_available():
            return "cuda:0"
        torch = _torch()
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req == "cpu":
        return "cpu"
    if req.startswith("cuda"):
        if not cuda_available():
            raise ConfigError(f"device {requested!r} requested but CUDA is not available on this machine")
        idx = int(req.split(":", 1)[1]) if ":" in req else 0
        count = _torch().cuda.device_count()
        if not 0 <= idx < count:
            raise ConfigError(f"CUDA device index {idx} out of range (found {count} device(s))")
        return f"cuda:{idx}"
    if req == "mps":
        torch = _torch()
        if not (getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()):
            raise ConfigError("device 'mps' requested but MPS is not available")
        return "mps"
    raise ConfigError(f"unsupported device {requested!r}")


def select_model(model: str, device: str) -> str:
    if model != "auto":
        return model
    return DEFAULT_MODEL_BY_DEVICE[device.split(":")[0]]


def hardware_info(device: str | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 2),
    }
    try:
        torch = _torch()
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            idx = int(device.split(":")[1]) if device and device.startswith("cuda:") else 0
            props = torch.cuda.get_device_properties(idx)
            info["gpu"] = props.name
            info["gpu_memory_gb"] = round(props.total_memory / 2**30, 2)
            info["cuda_runtime"] = torch.version.cuda
            info["cudnn"] = torch.backends.cudnn.version()
    except Exception as e:  # keep reporting usable even without torch
        info["torch_error"] = str(e)
    try:
        import cv2
        import ultralytics

        info["opencv"] = cv2.__version__
        info["ultralytics"] = ultralytics.__version__
    except Exception as e:
        info["import_error"] = str(e)
    if device:
        info["device"] = device
    return info

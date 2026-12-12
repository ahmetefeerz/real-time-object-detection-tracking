"""Module health check for the portfolio integration layer."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .config import AppConfig
from .schema import SCHEMA_VERSION


def health_check(cfg: AppConfig, check_webcam: bool = False) -> dict[str, Any]:
    """Return ``{"status": ok|degraded|fail, "checks": {...}}``. Runs one real inference."""
    from . import __version__
    from .hardware import hardware_info, resolve_device, select_model

    checks: dict[str, Any] = {}
    status = "ok"
    try:
        device = resolve_device(cfg.device)
        checks["device"] = {"ok": True, "device": device}
    except Exception as e:
        return {"status": "fail", "module": "rtdt", "version": __version__,
                "checks": {"device": {"ok": False, "error": str(e)}}}
    hw = hardware_info(device)
    checks["cuda"] = {"ok": True, "available": hw.get("cuda_available", False), "gpu": hw.get("gpu")}
    if not hw.get("cuda_available"):
        status = "degraded"  # CPU modu çalışır ama yavaştır
    try:
        from .detector import YoloDetector

        det = YoloDetector(select_model(cfg.model, device), device, imgsz=cfg.imgsz, weights_dir=cfg.weights_dir)
        t0 = time.perf_counter()
        det.detect([np.zeros((cfg.imgsz, cfg.imgsz, 3), np.uint8)])
        checks["model"] = {"ok": True, "model": det.model_name, "classes": len(det.names),
                           "first_inference_ms": round((time.perf_counter() - t0) * 1000, 1)}
    except Exception as e:
        checks["model"] = {"ok": False, "error": str(e)}
        status = "fail"
    try:
        from .tracker import ByteTrackTracker
        from .detector import Detections

        ByteTrackTracker(cfg.tracker).update(Detections.empty())
        checks["tracker"] = {"ok": True, "type": "bytetrack"}
    except Exception as e:
        checks["tracker"] = {"ok": False, "error": str(e)}
        status = "fail"
    try:
        import cv2

        checks["video_io"] = {"ok": "FFMPEG" in cv2.getBuildInformation(), "opencv": cv2.__version__}
        if not checks["video_io"]["ok"]:
            status = "fail"
        if check_webcam:
            cap = cv2.VideoCapture(0)
            checks["webcam"] = {"ok": bool(cap.isOpened())}
            cap.release()
    except Exception as e:
        checks["video_io"] = {"ok": False, "error": str(e)}
        status = "fail"
    return {"status": status, "module": "rtdt", "version": __version__, "schema_version": SCHEMA_VERSION,
            "checks": checks, "hardware": hw}

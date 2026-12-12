from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rtdt.detector import Detections  # noqa: E402


class StubDetector:
    """Deterministic detector for isolated unit tests only (never used in demos).

    Emits one box per scripted entry: ``script[frame_index] -> list[(x1,y1,x2,y2,conf,cls)]``.
    """

    names = {0: "person", 1: "bicycle", 2: "car"}
    model_name = "stub"

    def __init__(self, script=None, default=None):
        self.script = script or {}
        self.default = default if default is not None else [(10, 10, 60, 90, 0.9, 0)]
        self.calls = 0

    def detect(self, frames):
        out = []
        for _ in frames:
            rows = self.script.get(self.calls, self.default)
            self.calls += 1
            if not rows:
                out.append(Detections.empty())
                continue
            a = np.asarray(rows, dtype=np.float32)
            d = Detections(a[:, :4], a[:, 4], a[:, 5].astype(np.int64))
            d.speed_ms = {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.1}
            out.append(d)
        return out


@pytest.fixture
def stub_detector():
    return StubDetector


@pytest.fixture
def tiny_video(tmp_path) -> Path:
    """A short synthetic MJPG AVI (for pipeline I/O tests only)."""
    p = tmp_path / "tiny.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    assert w.isOpened()
    for i in range(12):
        f = np.full((120, 160, 3), 40, np.uint8)
        cv2.rectangle(f, (10 + i * 3, 20), (50 + i * 3, 90), (200, 200, 200), -1)
        w.write(f)
    w.release()
    return p


def bundled_image(name: str = "bus.jpg") -> Path:
    import ultralytics

    return Path(ultralytics.__file__).parent / "assets" / name


def weights_available(name: str = "yolo26n.pt") -> Path | None:
    p = ROOT / "weights" / name
    return p if p.exists() else None

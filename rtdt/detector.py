"""Object detection: a thin, validated wrapper around an Ultralytics YOLO model.

The detector returns plain NumPy arrays (``Detections``) so the tracker, renderer and
exporters never depend on Ultralytics result types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from .config import ConfigError
from .logging_utils import get_logger

log = get_logger("detector")


@dataclass
class Detections:
    """Detections for one frame. ``xyxy`` is (N, 4) float32 in original-frame pixels."""

    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray
    speed_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.xyxy = np.asarray(self.xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(self.conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(self.cls, dtype=np.int64).reshape(-1)
        n = len(self.xyxy)
        if not (len(self.conf) == n and len(self.cls) == n):
            raise ValueError(f"inconsistent detection lengths: boxes={n} conf={len(self.conf)} cls={len(self.cls)}")
        if n and not np.isfinite(self.xyxy).all():
            raise ValueError("non-finite box coordinates")
        if n and ((self.conf < 0) | (self.conf > 1)).any():
            raise ValueError("confidence outside [0, 1]")

    def __len__(self) -> int:
        return len(self.xyxy)

    @classmethod
    def empty(cls) -> Detections:
        return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))


class Detector(Protocol):
    names: dict[int, str]

    def detect(self, frames: Sequence[np.ndarray]) -> list[Detections]: ...


def resolve_class_filter(classes: list[str | int] | None, names: dict[int, str]) -> list[int] | None:
    """Turn a mixed list of class names/ids into validated model class ids."""
    if classes is None:
        return None
    by_name = {v.lower(): k for k, v in names.items()}
    ids: list[int] = []
    for c in classes:
        if isinstance(c, int):
            if c not in names:
                raise ConfigError(f"class id {c} not in model (0..{max(names)})")
            ids.append(c)
        else:
            key = c.strip().lower()
            if key.isdigit() and int(key) in names:
                ids.append(int(key))
            elif key in by_name:
                ids.append(by_name[key])
            else:
                raise ConfigError(f"unknown class name {c!r}; see `python main.py classes` for valid names")
    return sorted(set(ids))


class YoloDetector:
    """Ultralytics YOLO detector (detection task only)."""

    def __init__(
        self,
        model: str,
        device: str,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 640,
        classes: list[str | int] | None = None,
        half: bool = False,
        weights_dir: str | Path = "weights",
    ) -> None:
        from ultralytics import YOLO

        self.device = device
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.half = bool(half and device.startswith("cuda"))
        if half and not self.half:
            log.warning("half precision requested but device is not CUDA; using FP32", extra={"device": device})

        weights = self._resolve_weights(model, Path(weights_dir))
        try:
            self.model = YOLO(str(weights), task="detect")
        except Exception as e:
            raise RuntimeError(f"failed to load model {weights!s}: {e}") from e
        if getattr(self.model, "task", "detect") != "detect":
            raise ConfigError(f"model {model!r} is a '{self.model.task}' model; a detection model is required")
        self.model_name = Path(str(weights)).name
        self.names: dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        self.class_ids = resolve_class_filter(classes, self.names)
        log.info(
            "detector ready",
            extra={"model": self.model_name, "device": device, "imgsz": imgsz, "half": self.half, "classes": self.class_ids},
        )

    @staticmethod
    def _resolve_weights(model: str, weights_dir: Path) -> Path | str:
        p = Path(model)
        if p.suffix and p.exists():
            return p
        if p.parent != Path("."):
            raise ConfigError(f"model weights not found: {model}")
        # Bilinen bir model adı: weights/ altına indirilir, CWD kirlenmez.
        weights_dir.mkdir(parents=True, exist_ok=True)
        local = weights_dir / p.name
        if local.exists():
            return local
        from ultralytics.utils.downloads import attempt_download_asset

        try:
            return Path(attempt_download_asset(str(local)))
        except Exception as e:
            raise RuntimeError(f"could not obtain weights {model!r}: {e}") from e

    def warmup(self, shape: tuple[int, int] = (480, 640)) -> None:
        dummy = np.zeros((*shape, 3), dtype=np.uint8)
        self.detect([dummy])

    def detect(self, frames: Sequence[np.ndarray]) -> list[Detections]:
        if len(frames) == 0:
            return []
        for f in frames:
            if not isinstance(f, np.ndarray) or f.ndim != 3 or f.shape[2] != 3 or f.dtype != np.uint8:
                raise ValueError("frames must be HxWx3 uint8 BGR arrays")
        results = self.model.predict(
            list(frames),
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.class_ids,
            **({"quantize": 16} if self.half else {}),
            verbose=False,
        )
        out: list[Detections] = []
        for r in results:
            b = r.boxes
            if b is None or len(b) == 0:
                d = Detections.empty()
            else:
                d = Detections(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(np.int64))
            # Ultralytics batch hızlarını görüntü başına raporlar.
            d.speed_ms = {k: float(v) for k, v in (r.speed or {}).items() if v is not None}
            out.append(d)
        return out

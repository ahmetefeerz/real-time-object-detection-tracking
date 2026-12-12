"""Validated runtime configuration.

Configuration comes from (lowest to highest priority): dataclass defaults, a YAML file,
and explicit CLI overrides. Every value is validated in ``__post_init__`` so an invalid
config fails before any model or video is opened.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_EXPORT_FORMATS = frozenset({"json", "jsonl", "csv", "mot"})
VALID_DEVICES_PREFIX = ("auto", "cpu", "cuda", "mps")


class ConfigError(ValueError):
    """Raised when a configuration value is invalid."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


@dataclass
class TrackerConfig:
    """ByteTrack association parameters (same semantics as Ultralytics bytetrack.yaml)."""

    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True

    def __post_init__(self) -> None:
        for name in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "match_thresh"):
            v = getattr(self, name)
            _require(isinstance(v, (int, float)) and 0.0 <= v <= 1.0, f"tracker.{name} must be in [0, 1], got {v!r}")
        _require(
            self.track_low_thresh <= self.track_high_thresh,
            "tracker.track_low_thresh must be <= tracker.track_high_thresh",
        )
        _require(
            isinstance(self.track_buffer, int) and self.track_buffer >= 1,
            f"tracker.track_buffer must be a positive int, got {self.track_buffer!r}",
        )


@dataclass
class AppConfig:
    """Full pipeline configuration."""

    model: str = "auto"  # "auto" picks a size from hardware; otherwise a weights path/name
    device: str = "auto"  # auto | cpu | cuda | cuda:N
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    classes: list[str | int] | None = None  # None = all classes
    half: bool = False  # FP16, CUDA only
    batch_size: int = 1  # frames per inference call (file sources only)
    frame_stride: int = 1  # run detection on every Nth frame
    max_frames: int | None = None
    threaded_decode: bool = True
    warmup_frames: int = 10  # excluded from steady-state timing stats
    tracking: bool = True
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    output_dir: str = "outputs"
    run_name: str | None = None
    save_video: bool = True
    export_formats: list[str] = field(default_factory=lambda: ["json", "csv"])
    show: bool = False
    trail_length: int = 30
    weights_dir: str = "weights"

    def __post_init__(self) -> None:
        if isinstance(self.tracker, dict):
            self.tracker = TrackerConfig(**self.tracker)
        _require(isinstance(self.model, str) and self.model.strip() != "", "model must be a non-empty string")
        _require(
            isinstance(self.device, str) and self.device.startswith(VALID_DEVICES_PREFIX),
            f"device must be one of auto/cpu/cuda/cuda:N/mps, got {self.device!r}",
        )
        _require(isinstance(self.conf, (int, float)) and 0.0 < self.conf <= 1.0, f"conf must be in (0, 1], got {self.conf!r}")
        _require(isinstance(self.iou, (int, float)) and 0.0 < self.iou <= 1.0, f"iou must be in (0, 1], got {self.iou!r}")
        _require(
            isinstance(self.imgsz, int) and 32 <= self.imgsz <= 4096 and self.imgsz % 32 == 0,
            f"imgsz must be a multiple of 32 in [32, 4096], got {self.imgsz!r}",
        )
        _require(isinstance(self.batch_size, int) and 1 <= self.batch_size <= 64, "batch_size must be in [1, 64]")
        _require(isinstance(self.frame_stride, int) and self.frame_stride >= 1, "frame_stride must be >= 1")
        _require(self.max_frames is None or (isinstance(self.max_frames, int) and self.max_frames > 0), "max_frames must be > 0 or null")
        _require(isinstance(self.warmup_frames, int) and self.warmup_frames >= 0, "warmup_frames must be >= 0")
        _require(isinstance(self.trail_length, int) and self.trail_length >= 0, "trail_length must be >= 0")
        if self.classes is not None:
            _require(isinstance(self.classes, list) and len(self.classes) > 0, "classes must be a non-empty list or null")
            for c in self.classes:
                _require(isinstance(c, (str, int)) and not isinstance(c, bool), f"invalid class filter entry {c!r}")
                if isinstance(c, int):
                    _require(c >= 0, f"class id must be >= 0, got {c}")
        _require(isinstance(self.export_formats, list), "export_formats must be a list")
        unknown = set(self.export_formats) - VALID_EXPORT_FORMATS
        _require(not unknown, f"unknown export formats {sorted(unknown)}; valid: {sorted(VALID_EXPORT_FORMATS)}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        _require(not unknown, f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> AppConfig:
        """Load YAML (optional) then apply non-None overrides."""
        data: dict[str, Any] = {}
        if path is not None:
            p = Path(path)
            _require(p.is_file(), f"config file not found: {p}")
            try:
                loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
            except yaml.YAMLError as e:
                raise ConfigError(f"invalid YAML in {p}: {e}") from e
            _require(loaded is None or isinstance(loaded, dict), f"config root must be a mapping: {p}")
            data.update(loaded or {})
        for k, v in (overrides or {}).items():
            if v is None:
                continue
            if k == "tracker" and isinstance(v, dict):
                data["tracker"] = {**data.get("tracker", {}), **v}
            else:
                data[k] = v
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

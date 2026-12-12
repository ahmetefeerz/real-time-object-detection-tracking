"""Versioned output data contract.

Consumers (e.g. the portfolio integration hub) should check ``schema_version``.
Minor version bumps only add optional fields; major bumps may break consumers.
The machine-readable JSON Schema lives in ``schemas/frame_result.schema.json``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0.0"
SCHEMA_ID = "rtdt.frame_result"


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned box in absolute pixel coordinates of the original frame."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not (self.x2 >= self.x1 and self.y2 >= self.y1):
            raise ValueError(f"invalid box (x2<x1 or y2<y1): {self}")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


@dataclass(frozen=True)
class ImageDimensions:
    width: int
    height: int


@dataclass(frozen=True)
class ObjectRecord:
    """One detected (and optionally tracked) object in one frame.

    ``object_id`` is the persistent tracking ID, or ``None`` when tracking is disabled
    or the detection was not assigned to a confirmed track.
    """

    frame_id: int
    timestamp: float
    object_id: int | None
    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBox
    image_dimensions: ImageDimensions

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["confidence"] = round(self.confidence, 5)
        d["bounding_box"] = {k: round(v, 2) for k, v in d["bounding_box"].items()}
        d["timestamp"] = round(self.timestamp, 6)
        return d


@dataclass
class FrameResult:
    """All objects in one processed frame plus its timing breakdown (milliseconds)."""

    frame_id: int
    timestamp: float
    image_dimensions: ImageDimensions
    objects: list[ObjectRecord] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_ID,
            "schema_version": SCHEMA_VERSION,
            "frame_id": self.frame_id,
            "timestamp": round(self.timestamp, 6),
            "image_dimensions": asdict(self.image_dimensions),
            "objects": [o.to_dict() for o in self.objects],
            "timings_ms": {k: round(v, 3) for k, v in self.timings_ms.items()},
        }


CSV_COLUMNS = (
    "frame_id",
    "timestamp",
    "object_id",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "image_width",
    "image_height",
)


def object_to_csv_row(o: ObjectRecord) -> list[Any]:
    b = o.bounding_box
    return [
        o.frame_id,
        f"{o.timestamp:.6f}",
        "" if o.object_id is None else o.object_id,
        o.class_id,
        o.class_name,
        f"{o.confidence:.5f}",
        f"{b.x1:.2f}",
        f"{b.y1:.2f}",
        f"{b.x2:.2f}",
        f"{b.y2:.2f}",
        o.image_dimensions.width,
        o.image_dimensions.height,
    ]

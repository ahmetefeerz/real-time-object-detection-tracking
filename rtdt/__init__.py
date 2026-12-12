"""rtdt — real-time object detection and multi-object tracking."""

from .config import AppConfig, ConfigError, TrackerConfig
from .schema import SCHEMA_VERSION, BoundingBox, FrameResult, ImageDimensions, ObjectRecord

__version__ = "1.0.0"
__all__ = [
    "AppConfig", "ConfigError", "TrackerConfig", "SCHEMA_VERSION", "BoundingBox", "FrameResult",
    "ImageDimensions", "ObjectRecord", "__version__",
]

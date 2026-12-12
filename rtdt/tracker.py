"""Multi-object tracking with ByteTrack.

Uses the ByteTrack implementation shipped with Ultralytics (Kalman filter + two-stage
IoU association with high/low confidence detections) behind a small adapter, so the
tracker consumes our ``Detections`` instead of Ultralytics result objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import TrackerConfig
from .detector import Detections


@dataclass(frozen=True)
class Track:
    track_id: int
    xyxy: tuple[float, float, float, float]
    conf: float
    cls: int
    det_index: int  # index into the frame's Detections


class _BoxesView:
    """Minimal Results-like view (conf/cls/xywh + boolean indexing) expected by BYTETracker."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx) -> _BoxesView:
        return _BoxesView(self.xyxy[idx], self.conf[idx], self.cls[idx])


class ByteTrackTracker:
    def __init__(self, cfg: TrackerConfig | None = None, frame_rate: float = 30.0) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace

        self.cfg = cfg or TrackerConfig()
        # Ultralytics track_buffer'ı 30 FPS'e göre ölçekler; gerçek FPS'i iletiyoruz.
        args = IterableSimpleNamespace(tracker_type="bytetrack", **vars(self.cfg))
        self._impl = BYTETracker(args)
        self._impl.max_frames_lost = max(1, int(round(frame_rate / 30.0 * self.cfg.track_buffer)))

    def update(self, dets: Detections) -> list[Track]:
        view = _BoxesView(dets.xyxy.astype(np.float32), dets.conf.astype(np.float32), dets.cls.astype(np.float32))
        out = self._impl.update(view)
        tracks: list[Track] = []
        for row in np.asarray(out).reshape(-1, 8):
            x1, y1, x2, y2, tid, score, cls, idx = row.tolist()
            tracks.append(Track(int(tid), (x1, y1, x2, y2), float(score), int(cls), int(idx)))
        return tracks

    def reset(self) -> None:
        self._impl.reset()
        self._impl.reset_id()

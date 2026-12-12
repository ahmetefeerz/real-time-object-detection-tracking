"""Video source handling and the detect -> track -> render -> export pipeline."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .detector import Detections, Detector
from .logging_utils import get_logger
from .schema import BoundingBox, FrameResult, ImageDimensions, ObjectRecord
from .tracker import ByteTrackTracker

log = get_logger("video")


class VideoSourceError(RuntimeError):
    """Raised for missing, unreadable or corrupted video sources."""


def open_source(source: str | int) -> tuple[cv2.VideoCapture, bool]:
    """Open a file path or webcam index. Returns (capture, is_live)."""
    is_live = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
    if is_live:
        cap = cv2.VideoCapture(int(source))
        if not cap.isOpened():
            raise VideoSourceError(f"webcam {source} not available")
        return cap, True
    p = Path(source)
    if not p.exists():
        raise VideoSourceError(f"video file not found: {p}")
    if not p.is_file():
        raise VideoSourceError(f"not a file: {p}")
    if p.stat().st_size == 0:
        raise VideoSourceError(f"video file is empty: {p}")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise VideoSourceError(f"cannot decode video (corrupted or unsupported codec): {p}")
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise VideoSourceError(f"video contains no decodable frames: {p}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return cap, False


def iter_frames(cap: cv2.VideoCapture, threaded: bool = True, maxsize: int = 8) -> Iterator[tuple[np.ndarray, float]]:
    """Yield (frame, decode_ms). Threaded mode overlaps decoding with inference."""
    if not threaded:
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                return
            yield frame, (time.perf_counter() - t0) * 1000.0
    q: queue.Queue = queue.Queue(maxsize=maxsize)
    stop = threading.Event()

    def worker() -> None:
        while not stop.is_set():
            t0 = time.perf_counter()
            ok, frame = cap.read()
            q.put((frame, (time.perf_counter() - t0) * 1000.0) if ok else None)
            if not ok:
                return

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        while (item := q.get()) is not None:
            yield item
    finally:
        stop.set()
        while not q.empty():
            q.get_nowait()
        th.join(timeout=2)


class AsyncVideoWriter:
    """Encodes frames on a background thread so video encoding stays off the critical path."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], maxsize: int = 16) -> None:
        self._w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.ok = self._w.isOpened()
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.encode_ms: list[float] = []
        self._th = threading.Thread(target=self._loop, daemon=True)
        if self.ok:
            self._th.start()

    def _loop(self) -> None:
        while (f := self._q.get()) is not None:
            t0 = time.perf_counter()
            self._w.write(f)
            self.encode_ms.append((time.perf_counter() - t0) * 1000.0)

    def write(self, frame: np.ndarray) -> None:
        self._q.put(frame)  # dolu kuyruk geri basınç uygular

    def release(self) -> None:
        if self.ok:
            self._q.put(None)
            self._th.join()
        self._w.release()


def build_frame_result(
    frame_id: int, timestamp: float, shape: tuple[int, ...], dets: Detections, names: dict[int, str],
    tracker: ByteTrackTracker | None,
) -> tuple[FrameResult, float]:
    """Convert detections (and tracker output) into the versioned contract. Returns (result, tracking_ms)."""
    dims = ImageDimensions(width=int(shape[1]), height=int(shape[0]))
    objs: list[ObjectRecord] = []
    track_ms = 0.0
    if tracker is not None:
        t0 = time.perf_counter()
        tracks = tracker.update(dets)
        track_ms = (time.perf_counter() - t0) * 1000.0
        for t in tracks:
            x1, y1, x2, y2 = (float(v) for v in t.xyxy)
            x1, x2 = sorted((max(0.0, x1), min(dims.width, x2)))
            y1, y2 = sorted((max(0.0, y1), min(dims.height, y2)))
            objs.append(ObjectRecord(frame_id, timestamp, t.track_id, t.cls, names.get(t.cls, str(t.cls)),
                                     t.conf, BoundingBox(x1, y1, x2, y2), dims))
    else:
        for (x1, y1, x2, y2), c, k in zip(dets.xyxy.tolist(), dets.conf.tolist(), dets.cls.tolist()):
            objs.append(ObjectRecord(frame_id, timestamp, None, int(k), names.get(int(k), str(k)),
                                     float(c), BoundingBox(x1, y1, x2, y2), dims))
    return FrameResult(frame_id, timestamp, dims, objs), track_ms


def process_frame(detector: Detector, tracker: ByteTrackTracker | None, frame: np.ndarray,
                  frame_id: int, timestamp: float) -> FrameResult:
    """Documented single-frame inference interface (see docs/INTERFACE.md)."""
    dets = detector.detect([frame])[0]
    res, track_ms = build_frame_result(frame_id, timestamp, frame.shape, dets, detector.names, tracker)
    res.timings_ms = {**dets.speed_ms, "tracking": track_ms}
    return res


class Pipeline:
    """End-to-end video analysis: decode -> detect (batched) -> track -> render -> export."""

    def __init__(self, cfg, detector: Detector | None = None) -> None:
        from .hardware import resolve_device, select_model

        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.model = select_model(cfg.model, self.device)
        if detector is None:
            from .detector import YoloDetector

            detector = YoloDetector(self.model, self.device, cfg.conf, cfg.iou, cfg.imgsz, cfg.classes,
                                    cfg.half, cfg.weights_dir)
        self.detector = detector

    def run(self, source: str | int) -> dict:
        import json
        from datetime import datetime, timezone

        from .export import ResultExporter
        from .hardware import hardware_info
        from .metrics import TimingStats, memory_usage
        from .visualization import Renderer, plot_fps_timeline, plot_latency_breakdown, plot_track_timeline

        cfg = self.cfg
        cap, is_live = open_source(source)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not (0 < src_fps < 1000):
            src_fps = 30.0
        n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_live else -1
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        batch = 1 if is_live else cfg.batch_size
        stride = cfg.frame_stride
        eff_fps = src_fps / stride

        stem = "webcam" if is_live else Path(str(source)).stem
        run_name = cfg.run_name or f"{datetime.now():%Y%m%d-%H%M%S}_{stem}"
        out_dir = Path(cfg.output_dir) / run_name
        out_dir.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        meta = {
            "source": str(source), "is_live": is_live, "source_fps": src_fps, "source_frames": n_src,
            "width": width, "height": height, "model": getattr(self.detector, "model_name", self.model),
            "device": self.device, "imgsz": cfg.imgsz, "conf": cfg.conf, "frame_stride": stride,
            "batch_size": batch, "tracking": cfg.tracking, "started_at": started,
        }
        log.info("run start", extra={k: meta[k] for k in ("source", "model", "device", "width", "height", "source_fps")})

        tracker = ByteTrackTracker(cfg.tracker, frame_rate=eff_fps) if cfg.tracking else None
        renderer = Renderer(cfg.trail_length, meta["model"], self.device)
        exporter = ResultExporter(out_dir, cfg.export_formats, meta)
        writer = None
        if cfg.save_video:
            writer = AsyncVideoWriter(out_dir / "annotated.mp4", eff_fps, (width, height))
            if not writer.ok:
                log.warning("video writer unavailable; annotated video disabled")
                writer = None
        if hasattr(self.detector, "warmup"):
            self.detector.warmup((height or 480, width or 640))
        if self.device.startswith("cuda"):
            import torch

            # Allocator ilk inference'tan sonra hazır olur.
            torch.cuda.reset_peak_memory_stats(torch.device(self.device))

        stats = TimingStats(warmup=cfg.warmup_frames)
        per_frame: list[dict] = []
        spans: dict[int, list] = {}
        status, reason = "completed", None
        t_live0 = time.perf_counter()
        frames_iter = iter_frames(cap, threaded=cfg.threaded_decode and not is_live)
        src_idx = -1
        processed = 0
        pending: list[tuple[int, np.ndarray, float, float]] = []  # (frame_id, frame, decode_ms, wait_ms)
        stats.start()

        def flush() -> bool:
            nonlocal processed
            if not pending:
                return True
            t0 = time.perf_counter()
            dets_list = self.detector.detect([p[1] for p in pending])
            det_ms = (time.perf_counter() - t0) * 1000.0 / len(pending)
            for (fid, frame, dec_ms, wait_ms), dets in zip(pending, dets_list):
                ts = (time.perf_counter() - t_live0) if is_live else fid / src_fps
                fr, trk_ms = build_frame_result(fid, ts, frame.shape, dets, self.detector.names, tracker)
                for o in fr.objects:
                    if o.object_id is not None:
                        s = spans.setdefault(o.object_id, [fid, fid, o.class_name])
                        s[1] = fid
                t1 = time.perf_counter()
                hud = {"model": meta["model"], "device": self.device, "frame": fid,
                       "objects": len(fr.objects),
                       "fps": f"{1000.0 / per_frame[-1]['total']:.1f}" if per_frame else "-"}
                vis = renderer.draw(frame, fr.objects, hud) if (writer is not None or cfg.show) else None
                rnd_ms = (time.perf_counter() - t1) * 1000.0
                t2 = time.perf_counter()
                if writer is not None:
                    writer.write(vis)
                wr_ms = (time.perf_counter() - t2) * 1000.0
                timings = {"decode": dec_ms, **dets.speed_ms, "tracking": trk_ms, "render": rnd_ms, "write": wr_ms}
                timings["detect_wall"] = det_ms
                timings["total"] = wait_ms + det_ms + trk_ms + rnd_ms + wr_ms
                fr.timings_ms = timings
                exporter.write(fr)
                stats.add(timings, frames=stride)
                per_frame.append({"frame_id": fid, **timings})
                processed += 1
                if cfg.show:
                    cv2.imshow("rtdt", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        pending.clear()
                        return False
            pending.clear()
            return True

        try:
            while True:
                tw = time.perf_counter()
                item = next(frames_iter, None)
                wait_ms = (time.perf_counter() - tw) * 1000.0
                if item is None:
                    if not is_live and n_src > 0 and src_idx + 1 < n_src - 1:
                        status, reason = "terminated_early", f"decoder stopped at frame {src_idx + 1} of {n_src}"
                        log.warning(reason)
                    break
                frame, dec_ms = item
                src_idx += 1
                if src_idx % stride:
                    continue
                pending.append((src_idx, frame, dec_ms, wait_ms))
                if len(pending) >= batch and not flush():
                    status, reason = "stopped_by_user", "q pressed"
                    break
                if cfg.max_frames and processed + len(pending) >= cfg.max_frames:
                    break
            flush()
        except KeyboardInterrupt:
            status, reason = "interrupted", "KeyboardInterrupt"
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if cfg.show:
                cv2.destroyAllWindows()
            outputs = exporter.close()

        summary = stats.summary()
        if writer is not None and writer.encode_ms:
            # Arka plan kodlama süresi kritik yolda değil; ayrıca raporlanır.
            enc = np.asarray(writer.encode_ms)
            summary["background_encode_ms"] = {"mean": float(enc.mean()), "p95": float(np.percentile(enc, 95))}
        report = {
            "status": status, "reason": reason, "metadata": meta, "hardware": hardware_info(self.device),
            "performance": summary, "memory": memory_usage(self.device),
            "tracking": {"unique_track_ids": len(spans),
                         "mean_track_length_frames": float(np.mean([b - a + 1 for a, b, _ in spans.values()])) if spans else 0.0},
            "outputs": outputs, "output_dir": str(out_dir),
        }
        if writer is not None:
            report["outputs"]["annotated_video"] = str(out_dir / "annotated.mp4")
        with open(out_dir / "timings.csv", "w", encoding="utf-8", newline="") as fh:
            import csv as _csv

            keys = sorted({k for r in per_frame for k in r} - {"frame_id"})
            w = _csv.writer(fh)
            w.writerow(["frame_id", *keys])
            for r in per_frame:
                w.writerow([r["frame_id"], *(f"{r.get(k, 0.0):.3f}" for k in keys)])
        if per_frame:
            title = f"{meta['model']} · {self.device} · {width}x{height}"
            plot_fps_timeline([r["frame_id"] for r in per_frame], [r["total"] for r in per_frame],
                              [r.get("inference", 0.0) for r in per_frame], out_dir / "fps_timeline.png",
                              f"Per-frame throughput — {title}", min(cfg.warmup_frames, len(per_frame) - 1))
            if summary.get("latency_ms"):
                plot_latency_breakdown(summary["latency_ms"], out_dir / "latency_breakdown.png",
                                       f"Latency per stage, steady state — {title}")
        if spans:
            plot_track_timeline({k: tuple(v) for k, v in spans.items()}, out_dir / "track_timeline.png",
                                f"Track ID lifespans — {len(spans)} IDs")
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        log.info("run done", extra={"status": status, "frames": processed, "out": str(out_dir),
                                    "fps": round(summary.get("wall_clock_fps", 0.0), 2)})
        return report

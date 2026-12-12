"""Performance measurement and accuracy evaluation.

* ``TimingStats``  – per-stage latency/FPS statistics from real measurements.
* ``evaluate_detection`` – Precision / Recall / mAP50 / mAP50-95 via Ultralytics val on a
  labelled YOLO-format dataset. Returns ``status="unavailable"`` without ground truth.
* ``evaluate_tracking`` – CLEAR-MOT (MOTA, MOTP, ID switches) and IDF1 against MOT-format
  ground truth. Implemented here because ``py-motmetrics`` does not run on NumPy 2.
  HOTA is not implemented and is always reported as unavailable.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from scipy.optimize import linear_sum_assignment

from .logging_utils import get_logger

log = get_logger("metrics")


# --------------------------------------------------------------------------- timing
class Stopwatch:
    """``with sw: ...`` records elapsed milliseconds in ``sw.ms``."""

    def __init__(self) -> None:
        self.ms = 0.0

    def __enter__(self) -> Stopwatch:
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.ms = (time.perf_counter() - self._t0) * 1000.0


def _summary(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {}
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
        "min": float(a.min()),
    }


@dataclass
class TimingStats:
    """Collects per-frame stage timings; the first ``warmup`` frames are excluded from summaries."""

    warmup: int = 10
    stages: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    frames_seen: int = 0
    _wall_start: float | None = None
    _wall_steady_start: float | None = None
    _steady_frames: int = 0

    def start(self) -> None:
        self._wall_start = time.perf_counter()

    def add(self, timings_ms: dict[str, float], frames: int = 1) -> None:
        """Record one processed frame (``frames`` > 1 when a stride skipped frames)."""
        self.frames_seen += 1
        if self.frames_seen == self.warmup + 1:
            self._wall_steady_start = time.perf_counter() - timings_ms.get("total", 0.0) / 1000.0
        if self.frames_seen > self.warmup:
            self._steady_frames += frames
            for k, v in timings_ms.items():
                self.stages[k].append(float(v))

    def summary(self) -> dict[str, Any]:
        now = time.perf_counter()
        steady_wall = (now - self._wall_steady_start) if self._wall_steady_start else None
        total = self.stages.get("total", [])
        out: dict[str, Any] = {
            "frames_processed": self.frames_seen,
            "warmup_frames_excluded": min(self.warmup, self.frames_seen),
            "steady_state_frames": len(total),
            "latency_ms": {k: _summary(v) for k, v in self.stages.items()},
        }
        if total:
            out["avg_fps_pipeline"] = 1000.0 / float(np.mean(total))
        infer = self.stages.get("inference", [])
        if infer:
            out["avg_fps_inference_only"] = 1000.0 / float(np.mean(infer))
        if steady_wall and steady_wall > 0:
            out["wall_clock_fps"] = self._steady_frames / steady_wall
            out["steady_state_wall_s"] = steady_wall
        if self._wall_start is not None:
            out["total_wall_s"] = now - self._wall_start
        return out


def memory_usage(device: str | None = None) -> dict[str, float]:
    out = {"process_rss_mb": psutil.Process().memory_info().rss / 2**20}
    if device and device.startswith("cuda"):
        try:
            import torch

            out["cuda_max_allocated_mb"] = torch.cuda.max_memory_allocated(torch.device(device)) / 2**20
            out["cuda_max_reserved_mb"] = torch.cuda.max_memory_reserved(torch.device(device)) / 2**20
        except Exception as e:
            log.debug("cuda memory query failed", extra={"error": str(e)})
    return out


# --------------------------------------------------------------------------- detection eval
def evaluate_detection(
    weights: str,
    data: str | Path,
    device: str,
    imgsz: int = 640,
    batch: int = 16,
    half: bool = False,
    project: str | Path = "outputs/eval",
    name: str = "detection",
) -> dict[str, Any]:
    """Run Ultralytics validation on a labelled dataset (YOLO data YAML).

    Never fabricates numbers: if the dataset or its labels are missing the result is
    ``{"status": "unavailable", "reason": ...}``.
    """
    from ultralytics import YOLO

    data_s = str(data)
    is_builtin = not Path(data_s).exists() and data_s.endswith(".yaml") and "/" not in data_s and "\\" not in data_s
    if not Path(data_s).exists() and not is_builtin:
        return {"status": "unavailable", "reason": f"dataset config not found: {data_s}"}
    try:
        model = YOLO(weights)
        m = model.val(
            data=data_s, imgsz=imgsz, batch=batch, device=device, **({"quantize": 16} if half else {}),
            project=str(Path(project).resolve()), name=name, exist_ok=True, plots=True, verbose=False,
        )
    except FileNotFoundError as e:
        return {"status": "unavailable", "reason": f"ground-truth data missing: {e}"}
    except Exception as e:
        return {"status": "error", "reason": f"{type(e).__name__}: {e}"}
    box = m.box
    return {
        "status": "measured",
        "dataset": data_s,
        "weights": Path(weights).name,
        "imgsz": imgsz,
        "num_images": _count_val_images(data_s),
        "num_instances": int(m.nt_per_class.sum()) if getattr(m, "nt_per_class", None) is not None else None,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "speed_ms_per_image": {k: float(v) for k, v in (m.speed or {}).items()},
        "plots_dir": _rel(m.save_dir),
    }


def _rel(p: str | Path) -> str:
    """Path relative to CWD when possible (reports must not leak home-directory paths)."""
    try:
        return str(Path(p).resolve().relative_to(Path.cwd()))
    except ValueError:
        return Path(p).name


def _count_val_images(data: str) -> int | None:
    try:
        from ultralytics.data.utils import IMG_FORMATS, check_det_dataset

        val = check_det_dataset(data)["val"]
        paths = val if isinstance(val, list) else [val]
        return sum(1 for d in paths for f in Path(d).rglob("*") if f.suffix.lower().lstrip(".") in IMG_FORMATS)
    except Exception:
        return None


# --------------------------------------------------------------------------- MOT I/O
# frame -> list of (id, x1, y1, x2, y2, conf, cls, visibility)
MotData = dict[int, list[tuple[int, float, float, float, float, float, int, float]]]


def load_mot(path: str | Path, is_gt: bool = False) -> MotData:
    """Load a MOTChallenge text file (``frame,id,x,y,w,h,conf/flag,cls,vis[,...]``).

    For ground truth, column 7 is the "consider" flag; rows with flag 0 keep ``conf=0``.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"MOT file not found: {p}")
    data: MotData = defaultdict(list)
    for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 6:
            raise ValueError(f"{p}:{ln}: expected >= 6 comma-separated values")
        try:
            f, tid = int(float(parts[0])), int(float(parts[1]))
            x, y, w, h = map(float, parts[2:6])
            c = float(parts[6]) if len(parts) > 6 else 1.0
            cls = int(float(parts[7])) if len(parts) > 7 else (1 if is_gt else -1)
            vis = float(parts[8]) if len(parts) > 8 else 1.0
        except ValueError as e:
            raise ValueError(f"{p}:{ln}: {e}") from e
        data[f].append((tid, x, y, x + w, y + h, c, cls, vis))
    return dict(data)


def write_mot(path: str | Path, rows: list[tuple[int, int, float, float, float, float, float]]) -> None:
    """rows: (frame, id, x1, y1, x2, y2, conf) – written as MOTChallenge results."""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for f, tid, x1, y1, x2, y2, c in rows:
            fh.write(f"{f},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{c:.4f},-1,-1,-1\n")


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    a = a[:, None, :]
    b = b[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _match(iou: np.ndarray, thr: float) -> list[tuple[int, int]]:
    if iou.size == 0:
        return []
    cost = np.where(iou >= thr, 1.0 - iou, 1e6)
    rows, cols = linear_sum_assignment(cost)
    return [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= thr]


# MOT17 distractor classes: person_on_vehicle, static_person, distractor, reflection.
MOT17_DISTRACTORS = frozenset({2, 7, 8, 12})


def preprocess_mot17(gt: MotData, hyp: MotData, iou_thr: float = 0.5) -> tuple[MotData, MotData]:
    """MOTChallenge-style filtering: keep pedestrian GT with consider-flag=1; drop
    hypotheses that match distractor/ignored GT. Approximates the official devkit."""
    gt_out: MotData = {}
    hyp_out: MotData = {}
    for f in set(gt) | set(hyp):
        g = gt.get(f, [])
        h = hyp.get(f, [])
        ignore_idx = {i for i, r in enumerate(g) if r[6] in MOT17_DISTRACTORS or (r[6] == 1 and r[5] == 0)}
        keep_gt = [r for i, r in enumerate(g) if r[6] == 1 and r[5] != 0]
        drop_h: set[int] = set()
        if g and h and ignore_idx:
            iou = iou_matrix(np.array([r[1:5] for r in g]), np.array([r[1:5] for r in h]))
            for gi, hi in _match(iou, iou_thr):
                if gi in ignore_idx:
                    drop_h.add(hi)
        gt_out[f] = keep_gt
        hyp_out[f] = [r for i, r in enumerate(h) if i not in drop_h]
    return gt_out, hyp_out


def evaluate_tracking(gt: MotData, hyp: MotData, iou_thr: float = 0.5) -> dict[str, Any]:
    """CLEAR-MOT + identity metrics for one sequence.

    Matching per frame: previous GT->hyp correspondences are kept if IoU >= ``iou_thr``,
    the rest are solved with the Hungarian algorithm on (1 - IoU). An ID switch is counted
    when a GT object is matched to a different hypothesis ID than its last match.
    IDF1 uses a global GT-trajectory/hyp-trajectory bipartite matching (Ristani et al. 2016).
    """
    frames = sorted(set(gt) | set(hyp))
    num_gt = sum(len(gt.get(f, [])) for f in frames)
    num_hyp = sum(len(hyp.get(f, [])) for f in frames)
    if num_gt == 0:
        return {"status": "unavailable", "reason": "ground truth contains no objects"}

    last_match: dict[int, int] = {}
    tp = fn = fp = idsw = 0
    iou_sum = 0.0
    gt_ids = sorted({r[0] for f in frames for r in gt.get(f, [])})
    hyp_ids = sorted({r[0] for f in frames for r in hyp.get(f, [])})
    gi_of = {g: i for i, g in enumerate(gt_ids)}
    hi_of = {h: i for i, h in enumerate(hyp_ids)}
    overlap = np.zeros((len(gt_ids), len(hyp_ids)), dtype=np.int64)
    gt_len = np.zeros(len(gt_ids), dtype=np.int64)
    hyp_len = np.zeros(len(hyp_ids), dtype=np.int64)

    for f in frames:
        g = gt.get(f, [])
        h = hyp.get(f, [])
        g_ids = [r[0] for r in g]
        h_ids = [r[0] for r in h]
        for gid in g_ids:
            gt_len[gi_of[gid]] += 1
        for hid in h_ids:
            hyp_len[hi_of[hid]] += 1
        iou = iou_matrix(np.array([r[1:5] for r in g]).reshape(-1, 4), np.array([r[1:5] for r in h]).reshape(-1, 4))

        # Identity overlap for IDF1 (any valid pair counts).
        if iou.size:
            for gi_l, hi_l in zip(*np.nonzero(iou >= iou_thr)):
                overlap[gi_of[g_ids[gi_l]], hi_of[h_ids[hi_l]]] += 1

        matches: list[tuple[int, int]] = []
        used_g: set[int] = set()
        used_h: set[int] = set()
        for gi_l, gid in enumerate(g_ids):
            prev = last_match.get(gid)
            if prev is not None and prev in h_ids:
                hi_l = h_ids.index(prev)
                if hi_l not in used_h and iou[gi_l, hi_l] >= iou_thr:
                    matches.append((gi_l, hi_l))
                    used_g.add(gi_l)
                    used_h.add(hi_l)
        rem_g = [i for i in range(len(g)) if i not in used_g]
        rem_h = [i for i in range(len(h)) if i not in used_h]
        if rem_g and rem_h:
            sub = iou[np.ix_(rem_g, rem_h)]
            for r, c in _match(sub, iou_thr):
                gi_l, hi_l = rem_g[r], rem_h[c]
                prev = last_match.get(g_ids[gi_l])
                if prev is not None and prev != h_ids[hi_l]:
                    idsw += 1
                matches.append((gi_l, hi_l))
        for gi_l, hi_l in matches:
            last_match[g_ids[gi_l]] = h_ids[hi_l]
            iou_sum += iou[gi_l, hi_l]
        tp += len(matches)
        fn += len(g) - len(matches)
        fp += len(h) - len(matches)

    idtp = 0
    if overlap.size:
        r, c = linear_sum_assignment(-overlap)
        idtp = int(overlap[r, c].sum())
    idfn = num_gt - idtp
    idfp = num_hyp - idtp
    return {
        "status": "measured",
        "iou_threshold": iou_thr,
        "frames": len(frames),
        "num_gt_boxes": num_gt,
        "num_hyp_boxes": num_hyp,
        "num_gt_ids": len(gt_ids),
        "num_hyp_ids": len(hyp_ids),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "ID_switches": idsw,
        "MOTA": 1.0 - (fn + fp + idsw) / num_gt,
        "MOTP_mean_iou": (iou_sum / tp) if tp else 0.0,
        "precision": tp / num_hyp if num_hyp else 0.0,
        "recall": tp / num_gt,
        "IDTP": idtp,
        "IDFP": idfp,
        "IDFN": idfn,
        "IDP": idtp / num_hyp if num_hyp else 0.0,
        "IDR": idtp / num_gt,
        "IDF1": 2 * idtp / (num_gt + num_hyp),
        "HOTA": {"status": "unavailable", "reason": "not implemented; use TrackEval for HOTA"},
    }

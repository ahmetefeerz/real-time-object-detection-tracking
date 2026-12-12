"""Frame overlay (boxes, IDs, trails, telemetry HUD) and report plots."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .schema import ObjectRecord

# Validated categorical palette (light mode), see docs/PERFORMANCE.md.
PALETTE_HEX = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, SURFACE = "#191919", "#666666", "#ffffff"


def _bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


_PALETTE_BGR = [_bgr(c) for c in PALETTE_HEX]
_UNTRACKED_BGR = (200, 200, 200)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def color_for(object_id: int | None, class_id: int) -> tuple[int, int, int]:
    if object_id is None:
        return _PALETTE_BGR[class_id % len(_PALETTE_BGR)]
    return _PALETTE_BGR[object_id % len(_PALETTE_BGR)]


class Renderer:
    """Draws a restrained, legible operator overlay. Keeps per-ID motion trails."""

    def __init__(self, trail_length: int = 30, model_name: str = "", device: str = "") -> None:
        self.trail_length = trail_length
        self.model_name = model_name
        self.device = device
        self._trails: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=max(trail_length, 1)))

    def _scale(self, frame: np.ndarray) -> float:
        return max(0.5, min(frame.shape[:2]) / 720.0)

    def draw(self, frame: np.ndarray, objects: Iterable[ObjectRecord], hud: dict[str, Any] | None = None) -> np.ndarray:
        out = frame.copy()
        s = self._scale(out)
        thick = max(1, int(round(2 * s)))
        objs = list(objects)
        if hud is not None:
            self._hud(out, hud, s)  # önce HUD: etiketler üstte kalır
        live_ids = set()
        for o in objs:
            b = o.bounding_box
            x1, y1, x2, y2 = int(b.x1), int(b.y1), int(b.x2), int(b.y2)
            col = color_for(o.object_id, o.class_id)
            self._bracket_box(out, (x1, y1, x2, y2), col, thick)
            if o.object_id is not None and self.trail_length > 0:
                live_ids.add(o.object_id)
                self._trails[o.object_id].append(((x1 + x2) // 2, y2))
            tag = f"{o.class_name} {o.confidence:.2f}"
            if o.object_id is not None:
                tag = f"ID {o.object_id}  {tag}"
            self._label(out, tag, (x1, y1), col, s)
        for tid in list(self._trails):
            if tid not in live_ids:
                del self._trails[tid]
                continue
            pts = list(self._trails[tid])
            col = color_for(tid, 0)
            for i in range(1, len(pts)):
                alpha = i / len(pts)
                cv2.line(out, pts[i - 1], pts[i], col, max(1, int(thick * alpha)), cv2.LINE_AA)
        return out

    @staticmethod
    def _bracket_box(img: np.ndarray, box: tuple[int, int, int, int], col: tuple[int, int, int], t: int) -> None:
        x1, y1, x2, y2 = box
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 1, cv2.LINE_AA)
        L = max(6, int(min(x2 - x1, y2 - y1) * 0.2))
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(img, (cx, cy), (cx + dx * L, cy), col, t + 1, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + dy * L), col, t + 1, cv2.LINE_AA)

    @staticmethod
    def _label(img: np.ndarray, text: str, org: tuple[int, int], col: tuple[int, int, int], s: float) -> None:
        fs = 0.5 * s
        th = max(1, int(round(s)))
        (w, h), base = cv2.getTextSize(text, FONT, fs, th)
        x, y = org
        y_top = y - h - base - 6 if y - h - base - 6 >= 0 else y
        x = max(0, min(x, img.shape[1] - w - 8))
        cv2.rectangle(img, (x, y_top), (x + w + 8, y_top + h + base + 6), col, -1)
        lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
        ink = (11, 11, 11) if lum > 150 else (255, 255, 255)
        cv2.putText(img, text, (x + 4, y_top + h + 3), FONT, fs, ink, th, cv2.LINE_AA)

    def _hud(self, img: np.ndarray, hud: dict[str, Any], s: float) -> None:
        lines = [f"{k.upper():<9}{v}" for k, v in hud.items()]
        fs = 0.48 * s
        th = max(1, int(round(s)))
        lh = int(22 * s)
        w = max(cv2.getTextSize(ln, cv2.FONT_HERSHEY_PLAIN, fs * 2.1, th)[0][0] for ln in lines) + int(24 * s)
        h = lh * len(lines) + int(14 * s)
        x0, y0 = int(12 * s), int(12 * s)
        roi = img[y0 : y0 + h, x0 : x0 + w]
        if roi.size:
            img[y0 : y0 + h, x0 : x0 + w] = (roi * 0.35 + np.array([20, 20, 20]) * 0.65).astype(np.uint8)
            cv2.line(img, (x0, y0), (x0, y0 + h), _PALETTE_BGR[2], max(2, th + 1))
        for i, ln in enumerate(lines):
            cv2.putText(img, ln, (x0 + int(12 * s), y0 + int(10 * s) + lh * (i + 1) - int(6 * s)),
                        cv2.FONT_HERSHEY_PLAIN, fs * 2.1, (239, 239, 239), th, cv2.LINE_AA)


# --------------------------------------------------------------------------- plots
def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": "#cccccc",
        "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
        "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "legend.frameon": False, "axes.axisbelow": True,
    })
    return plt


def plot_fps_timeline(frame_ids: list[int], total_ms: list[float], infer_ms: list[float], out: Path,
                      title: str, warmup: int) -> Path:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
    fps = 1000.0 / np.maximum(np.asarray(total_ms), 1e-6)
    ax.plot(frame_ids, fps, color=PALETTE_HEX[0], lw=1.2, label="end-to-end pipeline FPS")
    if infer_ms:
        ax.plot(frame_ids, 1000.0 / np.maximum(np.asarray(infer_ms), 1e-6), color=PALETTE_HEX[1], lw=1.2,
                label="model inference-only FPS")
    if warmup and len(frame_ids) > warmup:
        ax.axvspan(frame_ids[0], frame_ids[warmup], color="#eeeeee", lw=0)
        ax.text(frame_ids[0], ax.get_ylim()[1] * 0.97, " warm-up (excluded)", va="top", fontsize=8, color=INK_2)
    ax.set_xlabel("frame")
    ax.set_ylabel("frames per second")
    ax.set_title(title, loc="left")
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_latency_breakdown(latency: dict[str, dict[str, float]], out: Path, title: str) -> Path:
    plt = _mpl()
    stages = [k for k in ("decode", "preprocess", "inference", "postprocess", "tracking", "render", "write") if k in latency]
    p50 = [latency[k]["p50"] for k in stages]
    p95 = [latency[k]["p95"] for k in stages]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=130)
    y = np.arange(len(stages))
    ax.barh(y - 0.18, p50, height=0.34, color=PALETTE_HEX[0], label="p50")
    ax.barh(y + 0.18, p95, height=0.34, color=PALETTE_HEX[1], label="p95")
    for yi, v in zip(y, p95):
        ax.text(v, yi + 0.18, f" {v:.1f}", va="center", fontsize=8, color=INK_2)
    shown = {"decode": "decode (bg thread)", "write": "write (enqueue)"}
    ax.set_yticks(y, [shown.get(k, k) for k in stages])
    ax.invert_yaxis()
    ax.set_xlabel("milliseconds per frame")
    ax.set_title(title, loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_track_timeline(spans: dict[int, tuple[int, int, str]], out: Path, title: str, max_tracks: int = 60) -> Path:
    """Gantt of track lifespans: one row per persistent ID."""
    plt = _mpl()
    items = sorted(spans.items(), key=lambda kv: (kv[1][0], kv[0]))[:max_tracks]
    if len(spans) > max_tracks:
        title += f" (first {max_tracks} by start frame)"
    classes = sorted({c for _, (_, _, c) in items})
    cmap = {c: PALETTE_HEX[i % len(PALETTE_HEX)] for i, c in enumerate(classes[: len(PALETTE_HEX)])}
    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.16 * len(items) + 1.2)), dpi=130)
    for row, (tid, (a, b, c)) in enumerate(items):
        ax.barh(row, b - a + 1, left=a, height=0.7, color=cmap.get(c, "#999999"))
    ax.set_yticks(range(len(items)), [str(t) for t, _ in items], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("frame")
    ax.set_ylabel("track ID")
    ax.set_title(title, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in cmap.values()]
    ax.legend(handles, list(cmap), loc="lower right", fontsize=8, ncol=min(4, len(cmap)))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_model_tradeoff(rows: list[dict[str, Any]], out: Path, title: str) -> Path:
    """Grouped bars: steady-state FPS per model/device configuration."""
    plt = _mpl()
    labels = [r["label"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.4), dpi=130)
    y = np.arange(len(rows))
    ax.barh(y - 0.18, [r["fps_pipeline"] for r in rows], height=0.34, color=PALETTE_HEX[0], label="end-to-end FPS")
    ax.barh(y + 0.18, [r["fps_inference"] for r in rows], height=0.34, color=PALETTE_HEX[1], label="inference-only FPS")
    for yi, r in zip(y, rows):
        ax.text(r["fps_pipeline"], yi - 0.18, f" {r['fps_pipeline']:.0f}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("frames per second (steady state)")
    ax.set_title(title, loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out

"""Reproducible throughput benchmark over model sizes and optimisation settings.

    python scripts/benchmark.py --source data/videos/bangkok_traffic.webm

Every row is a real pipeline run (decode -> detect -> track -> export) on the same video;
annotated-video writing is disabled so rows compare the analysis path only.
Writes docs/benchmark_results.json and docs/assets/model_tradeoff.png.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rtdt.config import AppConfig  # noqa: E402
from rtdt.hardware import cuda_available, hardware_info  # noqa: E402
from rtdt.logging_utils import setup_logging  # noqa: E402
from rtdt.video_processor import Pipeline  # noqa: E402
from rtdt.visualization import plot_model_tradeoff  # noqa: E402

GPU_RUNS = [
    ("yolo26n · cuda · fp32 · 640", dict(model="yolo26n.pt", device="cuda")),
    ("yolo26s · cuda · fp32 · 640 (default)", dict(model="yolo26s.pt", device="cuda")),
    ("yolo26m · cuda · fp32 · 640", dict(model="yolo26m.pt", device="cuda")),
    ("yolo26s · cuda · fp16 · 640", dict(model="yolo26s.pt", device="cuda", half=True)),
    ("yolo26s · cuda · fp32 · 480", dict(model="yolo26s.pt", device="cuda", imgsz=480)),
    ("yolo26s · cuda · fp32 · 960", dict(model="yolo26s.pt", device="cuda", imgsz=960)),
    ("yolo26s · cuda · batch 4", dict(model="yolo26s.pt", device="cuda", batch_size=4)),
    ("yolo26s · cuda · stride 2", dict(model="yolo26s.pt", device="cuda", frame_stride=2)),
    ("yolo26s · cuda · sync decode", dict(model="yolo26s.pt", device="cuda", threaded_decode=False)),
]
CPU_RUNS = [
    ("yolo26n · cpu · fp32 · 640", dict(model="yolo26n.pt", device="cpu")),
    ("yolo26s · cpu · fp32 · 640", dict(model="yolo26s.pt", device="cpu")),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--cpu-max-frames", type=int, default=200)
    ap.add_argument("--eval-dir", default="outputs/eval", help="detection eval JSONs to join (optional)")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    setup_logging("WARNING")

    runs = (GPU_RUNS if cuda_available() else []) + CPU_RUNS

    def one(label: str, kw: dict, tag: str) -> dict:
        cfg = AppConfig(save_video=False, export_formats=["json"], output_dir="outputs/benchmark", run_name=tag,
                        max_frames=a.cpu_max_frames if kw["device"] == "cpu" else None, **kw)
        rep = Pipeline(cfg).run(a.source)
        perf, lat = rep["performance"], rep["performance"]["latency_ms"]
        return {"status": rep["status"], "frames": perf["frames_processed"],
                "fps_pipeline": perf.get("avg_fps_pipeline", 0.0),
                "fps_wall_clock_source_frames": perf.get("wall_clock_fps", 0.0),
                "fps_inference": perf.get("avg_fps_inference_only", 0.0),
                "detect_ms_p50": lat["detect_wall"]["p50"], "total_ms_p50": lat["total"]["p50"],
                "total_ms_p95": lat["total"]["p95"], "unique_track_ids": rep["tracking"]["unique_track_ids"],
                "memory": rep["memory"]}

    # Isınma: GPU saatleri ve cuDNN autotune ölçüme girmesin.
    one(*runs[0], tag="warmup")
    samples: dict[str, list[dict]] = {label: [] for label, _ in runs}
    for rep_i in range(a.repeats):
        order = runs if rep_i % 2 == 0 else list(reversed(runs))  # sıra etkisini dengele
        for label, kw in order:
            samples[label].append(one(label, kw, f"{label.split(' (')[0]}_r{rep_i}".replace(" · ", "_").replace(" ", "")))
            print(f"[{rep_i + 1}/{a.repeats}] {label:<40} {samples[label][-1]['fps_pipeline']:6.1f} FPS", flush=True)

    rows = []
    for label, kw in runs:
        ss = samples[label]
        med = lambda k: float(statistics.median(x[k] for x in ss))  # noqa: E731
        rng = lambda k: [float(min(x[k] for x in ss)), float(max(x[k] for x in ss))]  # noqa: E731
        rows.append({"label": label, **kw, "repeats": len(ss), "frames": ss[0]["frames"],
                     "fps_pipeline": med("fps_pipeline"), "fps_pipeline_range": rng("fps_pipeline"),
                     "fps_wall_clock_source_frames": med("fps_wall_clock_source_frames"),
                     "fps_inference": med("fps_inference"), "fps_inference_range": rng("fps_inference"),
                     "detect_ms_p50": med("detect_ms_p50"), "total_ms_p50": med("total_ms_p50"),
                     "total_ms_p95": med("total_ms_p95"), "unique_track_ids": ss[0]["unique_track_ids"],
                     "memory_last_run": ss[-1]["memory"]})

    for r in rows:
        if r.get("imgsz", 640) != 640 or r.get("half"):
            continue  # mAP yalnızca ölçüldüğü ayarlarda (fp32, 640) eşlenir
        f = Path(a.eval_dir) / f"detection_{Path(r['model']).stem}.json"
        if f.exists():
            ev = json.loads(f.read_text(encoding="utf-8"))
            if ev.get("status") == "measured":
                r["coco128_mAP50-95"] = ev["mAP50-95"]

    out = ROOT / a.out
    (out / "assets").mkdir(parents=True, exist_ok=True)
    doc = {"source": a.source, "hardware": hardware_info("cuda:0" if cuda_available() else "cpu"), "rows": rows}
    (out / "benchmark_results.json").write_text(json.dumps(doc, indent=2, default=str), encoding="utf-8")
    plot_model_tradeoff(rows, out / "assets" / "model_tradeoff.png",
                        "Throughput by configuration (1080p video, median of 3)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

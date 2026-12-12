"""Command-line entry point.

    python main.py run --source video.mp4
    python main.py run --source 0                 # webcam
    python main.py health
    python main.py classes
    python main.py eval-detection --data coco128.yaml
    python main.py eval-tracking --gt gt.txt --pred results_mot.txt [--mot17]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rtdt.config import AppConfig, ConfigError
from rtdt.logging_utils import get_logger, setup_logging

log = get_logger("cli")

EXIT_OK, EXIT_CONFIG, EXIT_SOURCE, EXIT_RUNTIME = 0, 2, 3, 4


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="YAML config file")
    p.add_argument("--model", default=None, help="'auto' or weights name/path (e.g. yolo26s.pt)")
    p.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:N")
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--half", action="store_true", default=None, help="FP16 inference (CUDA only)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rtdt", description="Real-time object detection & tracking")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--log-format", choices=("text", "json"), default="text")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process a video file or webcam")
    _common(r)
    r.add_argument("--source", required=True, help="video path or webcam index (e.g. 0)")
    r.add_argument("--conf", type=float, default=None)
    r.add_argument("--iou", type=float, default=None)
    r.add_argument("--classes", default=None, help="comma-separated class names or ids, e.g. person,car")
    r.add_argument("--batch-size", type=int, default=None)
    r.add_argument("--frame-stride", type=int, default=None)
    r.add_argument("--max-frames", type=int, default=None)
    r.add_argument("--no-track", action="store_true")
    r.add_argument("--no-video", action="store_true")
    r.add_argument("--no-threaded-decode", action="store_true")
    r.add_argument("--export", default=None, help="comma-separated: json,jsonl,csv,mot")
    r.add_argument("--output-dir", default=None)
    r.add_argument("--run-name", default=None)
    r.add_argument("--show", action="store_true", default=None)

    h = sub.add_parser("health", help="report module health as JSON")
    _common(h)
    h.add_argument("--check-webcam", action="store_true", help="also try to open webcam 0")

    c = sub.add_parser("classes", help="list model class ids and names")
    _common(c)

    e = sub.add_parser("eval-detection", help="Precision/Recall/mAP on a labelled YOLO dataset")
    _common(e)
    e.add_argument("--data", required=True, help="dataset YAML (e.g. coco128.yaml)")
    e.add_argument("--batch", type=int, default=16)
    e.add_argument("--out", default="outputs/eval")

    t = sub.add_parser("eval-tracking", help="MOTA/IDF1/ID switches vs MOT-format ground truth")
    t.add_argument("--gt", required=True)
    t.add_argument("--pred", required=True)
    t.add_argument("--iou", type=float, default=0.5)
    t.add_argument("--mot17", action="store_true", help="apply MOT17 pedestrian/distractor filtering")
    t.add_argument("--out", default=None, help="write JSON result here")
    return ap


def _load_cfg(a: argparse.Namespace) -> AppConfig:
    ov = {"model": a.model, "device": a.device, "imgsz": a.imgsz, "half": a.half}
    if a.cmd == "run":
        ov.update({
            "conf": a.conf, "iou": a.iou, "batch_size": a.batch_size, "frame_stride": a.frame_stride,
            "max_frames": a.max_frames, "output_dir": a.output_dir, "run_name": a.run_name, "show": a.show,
            "classes": [c.strip() for c in a.classes.split(",") if c.strip()] if a.classes else None,
            "export_formats": [f.strip() for f in a.export.split(",") if f.strip()] if a.export else None,
        })
        if a.no_track:
            ov["tracking"] = False
        if a.no_video:
            ov["save_video"] = False
        if a.no_threaded_decode:
            ov["threaded_decode"] = False
    return AppConfig.load(a.config, ov)


def cmd_health(a: argparse.Namespace) -> int:
    from rtdt.health import health_check

    rep = health_check(_load_cfg(a), check_webcam=a.check_webcam)
    print(json.dumps(rep, indent=2))
    return EXIT_OK if rep["status"] != "fail" else EXIT_RUNTIME


def cmd_classes(a: argparse.Namespace) -> int:
    from rtdt.detector import YoloDetector
    from rtdt.hardware import resolve_device, select_model

    cfg = _load_cfg(a)
    dev = resolve_device(cfg.device)
    det = YoloDetector(select_model(cfg.model, dev), dev, weights_dir=cfg.weights_dir)
    for k, v in det.names.items():
        print(f"{k:>3}  {v}")
    return EXIT_OK


def cmd_run(a: argparse.Namespace) -> int:
    from rtdt.video_processor import Pipeline

    rep = Pipeline(_load_cfg(a)).run(a.source)
    perf = rep["performance"]
    print(json.dumps({
        "status": rep["status"], "output_dir": rep["output_dir"], "frames": perf["frames_processed"],
        "wall_clock_fps": round(perf.get("wall_clock_fps", 0.0), 2),
        "avg_fps_inference_only": round(perf.get("avg_fps_inference_only", 0.0), 2),
        "unique_track_ids": rep["tracking"]["unique_track_ids"],
    }, indent=2))
    return EXIT_OK if rep["status"] in ("completed", "stopped_by_user") else EXIT_RUNTIME


def cmd_eval_detection(a: argparse.Namespace) -> int:
    from rtdt.detector import YoloDetector
    from rtdt.hardware import resolve_device, select_model
    from rtdt.metrics import evaluate_detection

    cfg = _load_cfg(a)
    dev = resolve_device(cfg.device)
    weights = YoloDetector._resolve_weights(select_model(cfg.model, dev), Path(cfg.weights_dir))
    rep = evaluate_detection(str(weights), a.data, dev, cfg.imgsz, a.batch, cfg.half, a.out,
                             name=f"detection_{Path(str(weights)).stem}")
    print(json.dumps(rep, indent=2))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"detection_{Path(str(weights)).stem}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return EXIT_OK if rep["status"] == "measured" else EXIT_RUNTIME


def cmd_eval_tracking(a: argparse.Namespace) -> int:
    from rtdt.metrics import evaluate_tracking, load_mot, preprocess_mot17

    gt, hyp = load_mot(a.gt, is_gt=True), load_mot(a.pred)
    if a.mot17:
        gt, hyp = preprocess_mot17(gt, hyp, a.iou)
    rep = evaluate_tracking(gt, hyp, a.iou)
    rep["mot17_preprocessing"] = bool(a.mot17)
    print(json.dumps(rep, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return EXIT_OK if rep["status"] == "measured" else EXIT_RUNTIME


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    setup_logging(a.log_level, a.log_format)
    handlers = {"run": cmd_run, "health": cmd_health, "classes": cmd_classes,
                "eval-detection": cmd_eval_detection, "eval-tracking": cmd_eval_tracking}
    from rtdt.video_processor import VideoSourceError

    try:
        return handlers[a.cmd](a)
    except ConfigError as e:
        log.error("configuration error", extra={"error": str(e)})
        return EXIT_CONFIG
    except VideoSourceError as e:
        log.error("video source error", extra={"error": str(e)})
        return EXIT_SOURCE
    except (FileNotFoundError, ValueError) as e:
        log.error("input error", extra={"error": str(e)})
        return EXIT_CONFIG
    except RuntimeError as e:
        log.error("runtime error", extra={"error": str(e)})
        return EXIT_RUNTIME


if __name__ == "__main__":
    sys.exit(main())

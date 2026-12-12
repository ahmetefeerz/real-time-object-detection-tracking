# TASK_STATUS: real-time-object-detection-tracking

_Last updated: 2026-12-12_

## Completed (verified)

| Task | Verification |
|---|---|
| Modular package `rtdt/` (config, hardware, detector, tracker, video_processor, metrics, visualization, schema, export, health, logging) + `main.py` CLI | 46/46 pytest pass |
| Video file input, error handling for missing/empty/corrupted/directory sources | `tests/test_pipeline.py` |
| CPU and CUDA modes, auto device detection (no CUDA assumption) | health check on `cuda:0` and `cpu` (exit 0); CPU benchmark rows |
| Confidence threshold, resolution, class filter (names or ids) | `tests/test_detector.py`, `tests/test_config.py` |
| YOLO26 detection, ByteTrack persistent IDs, confidence display, trails, telemetry overlay | demo run, 706/706 frames, visual inspection of `docs/assets/demo_frame_*.jpg` |
| FPS and per-stage latency, memory (RSS + CUDA peak) | `docs/demo_report.json` |
| Exports: annotated MP4, JSON, JSONL, CSV, MOT | demo run outputs + contract tests |
| Versioned data contract v1.0.0 + JSON Schema + health check | `tests/test_pipeline.py::test_json_schema_file_matches_contract`, `docs/INTERFACE.md` |
| Detection evaluation P/R/mAP50/mAP50-95 | measured on COCO128 for yolo26 n/s/m |
| Tracking evaluation (MOTA, MOTP, ID switches, IDF1) | implemented; verified against hand-computed cases only |
| Optimization study (model size, FP16, resolution, batch, stride, threaded decode, async write) | `docs/PERFORMANCE.md`, median of 3 runs |
| Plots: FPS timeline, latency breakdown, track-ID timeline, model trade-off, PR curve | `docs/assets/` |
| README, THIRD_PARTY_NOTICES, LICENSE (AGPL-3.0), .gitignore, requirements, pyproject | files present; secret/personal-path scan clean |
| GitHub Actions CI (Ubuntu + Windows, Python 3.12, CPU) | run 48972769803 passed: health check + full test suite incl. real yolo26n inference |

## Key measured results
- Default (yolo26s, CUDA, 1080p, writing video): **36.2 FPS** wall-clock, p50 26.3 ms / p95 34.2 ms.
- Batch 4: 81.0 FPS (analysis only). CPU yolo26n: 21.7 FPS.
- yolo26s COCO128: mAP50-95 0.577 (training-split images, so optimistic).
- Async video writing: 23.6 → 36.0 FPS.

## Remaining / not done
- Tracking metrics on real ground truth (MOT17 is about 5.5 GB; not downloaded). Status: **unavailable**.
- HOTA: not implemented.
- Webcam path: implemented, **not tested on hardware**.

- Detection accuracy on a held-out set (COCO val2017): not run.

## Known issues
- Ultralytics ByteTrack skips ID numbers (unconfirmed tracks use them up), so IDs are unique but not contiguous.
- Batched inference is not bit-identical to batch 1 (ID sets match in 113/706 frames, counts in 702/706, box diff ≤ 7.9 px).
- 277 IDs on the demo video: scene cuts and no re-ID.

## Dependencies
Python ≥ 3.10; torch 2.11 (cu128 or cpu); ultralytics 8.4.234; opencv-python 5.1; numpy, scipy, pyyaml, psutil, matplotlib, lap. (`py-motmetrics` was rejected: it is incompatible with NumPy 2.)

## Integration readiness
**Ready.** Stable `rtdt.frame_result` v1.0.0 contract (JSONL stream + JSON Schema), Python API, `health` command with exit codes. No dependency on other portfolio projects.

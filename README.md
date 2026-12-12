# Real-Time Object Detection & Tracking

Video analysis pipeline that detects and classifies objects with a pretrained **YOLO26** model (Ultralytics) and gives each one a **persistent ID** across frames with **ByteTrack**. It reports measured FPS/latency and exports annotated video plus structured results (JSON / JSONL / CSV / MOTChallenge) under a versioned data contract.

![demo](docs/assets/demo.gif)

*yolo26s on CUDA, 1920×1080 public-domain traffic footage. Each box shows its track ID, class and confidence. Lines trace recent motion; the panel at top left shows live run statistics.*

**Measured on an RTX 4060 Laptop GPU** ([full report](docs/PERFORMANCE.md)):

| | |
|---|---|
| End-to-end on 1080p, writing annotated video | **36.2 FPS** wall-clock (source is 30 FPS), latency p50 26.3 ms / p95 34.2 ms |
| Analysis only, batch 4 | 81.0 FPS (median of 3 runs) |
| CPU (yolo26n) | 21.7 FPS |
| yolo26s on COCO128 | P 0.810 · R 0.638 · mAP50 0.754 · mAP50-95 0.577 (*COCO128 is from the training split; see the caveat in the report*) |
| Tracking metrics on the demo video | **not available**: the video has no ground-truth tracks |

---

## Problem

Video analytics systems (traffic monitoring, surveillance review, autonomous-platform perception) need more than per-frame detections. They need to know that the car in frame 120 is the **same** car in frame 180. That requires a detector accurate enough to find objects at real-time rates, an association step that keeps IDs through brief misses, and honest measurement of speed and accuracy on the actual hardware.

## Architecture

```
            ┌───────────────┐  frames   ┌───────────┐ Detections ┌───────────┐ tracks ┌──────────────┐
 file/cam ─►│ video_processor│─────────►│ detector  │───────────►│ tracker   │───────►│ FrameResult  │─► exporters (json/jsonl/csv/mot)
            │ threaded decode│  batch N │ YOLO26    │  numpy     │ ByteTrack │        │ schema v1.0.0│─► visualization ─► AsyncVideoWriter
            └───────────────┘           └───────────┘            └───────────┘        └──────────────┘─► metrics (timing, memory)
                     ▲ config.py (validated)    hardware.py (device + model auto-selection)     health.py (integration check)
```

| Module | Responsibility |
|---|---|
| `rtdt/config.py` | dataclass config, YAML + CLI overrides, validation before any I/O |
| `rtdt/hardware.py` | device discovery (`auto` never assumes CUDA), model-size choice, hardware info |
| `rtdt/detector.py` | Ultralytics YOLO wrapper → plain NumPy `Detections`; class filtering by name or id |
| `rtdt/tracker.py` | ByteTrack (Ultralytics implementation) behind an adapter that takes our `Detections` |
| `rtdt/video_processor.py` | source opening and error handling, threaded decode, batching, frame stride, run loop, reports |
| `rtdt/visualization.py` | overlay (boxes, IDs, confidence, trails, telemetry panel) and report plots |
| `rtdt/metrics.py` | latency/FPS statistics, memory, P/R/mAP via Ultralytics val, CLEAR-MOT + IDF1 |
| `rtdt/schema.py`, `rtdt/export.py` | versioned output contract and streaming exporters |
| `rtdt/health.py` | health check that runs one real inference |
| `main.py` | CLI: `run`, `health`, `classes`, `eval-detection`, `eval-tracking` |

## Model selection

YOLO26 is the current Ultralytics detector family (NMS-free head, COCO-pretrained, 80 classes). Sizes were chosen by measurement, not assumption. On this GPU at batch size 1, per-call overhead dominates, so n, s and m run within ~10% of each other. **yolo26s** gives a clear accuracy gain over n for ~4% throughput and is the GPU default. On CPU only **yolo26n** gets near real time, so `model: auto` picks it there. No custom training was done: there was no labelled domain dataset, and COCO classes cover the target objects.

## Detection & tracking method

1. **Detection:** frames are resized and padded to `imgsz` (default 640) and run through YOLO26. Boxes come back in original-frame pixels. Thresholds: `conf` 0.25, `iou` 0.7. An optional class filter is applied inside the model.
2. **Tracking (ByteTrack):** a Kalman filter predicts each track. Detections are split by score: high-score ones (≥ 0.25) are matched first by IoU and fused score, then **low-score detections (0.1–0.25) are used to recover tracks** that would otherwise break under occlusion or blur. That second stage is ByteTrack's key idea. Unmatched tracks stay alive for `track_buffer` frames, scaled to the real source FPS.
3. **Outputs:** each tracked object becomes an `ObjectRecord` (frame_id, timestamp, object_id, class_id, class_name, confidence, bounding_box, image_dimensions). These are streamed to the exporters and drawn on the frame.

## Installation

Requires Python ≥ 3.10 (tested on 3.14.6) and optionally an NVIDIA GPU with a recent driver.

```powershell
python -m venv .venv
.venv\Scripts\activate
# GPU (CUDA 12.8 wheels):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# or CPU only:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python main.py health
```

Weights (`yolo26*.pt`) download automatically into `weights/` on first use. Datasets download into `datasets/`. Neither is committed.

## Usage

```powershell
# video file → outputs/<run>/annotated.mp4 + results.* + report.json + plots
python main.py run --source path\to\video.mp4

# webcam 0, live window (press q to stop)
python main.py run --source 0 --show

# common options
python main.py run --source v.mp4 --device cpu --model yolo26n.pt --conf 0.4 --imgsz 960 `
    --classes person,car,truck --batch-size 4 --export jsonl,csv,mot --run-name myrun

python main.py classes                                    # class ids and names
python main.py eval-detection --data coco128.yaml         # P / R / mAP50 / mAP50-95
python main.py eval-tracking --gt gt.txt --pred outputs\myrun\results_mot.txt --mot17
python scripts\benchmark.py --source v.mp4                # configuration benchmark
```

All defaults are in [`configs/default.yaml`](configs/default.yaml); pass `--config` to use your own. Add `--log-format json` for structured logs.

The demo video used here is public domain: [Bangkok Traffic During Enduring Partners 26](https://commons.wikimedia.org/wiki/File:Bangkok_Traffic_During_Enduring_Partners_26_(1009429).webm). Save it as `data/videos/bangkok_traffic.webm` to reproduce the reported numbers.

## Integration interface

The integration format is `results.jsonl`: one `rtdt.frame_result` v1.0.0 record per frame, with a [JSON Schema](schemas/frame_result.schema.json). The module also offers a Python API (`Pipeline.run`, `process_frame`) and `python main.py health` (exit 0 ok/degraded, 4 fail). See **[docs/INTERFACE.md](docs/INTERFACE.md)**. The project runs fully without any integration system.

## Hardware requirements

| | Minimum | Tested |
|---|---|---|
| CPU-only | 4 cores, 8 GB RAM (yolo26n ≈ 22 FPS on a 12th-gen Intel laptop) | ✔ |
| GPU | NVIDIA with CUDA 12.x driver; ≤ 260 MB of GPU memory used across all tested configurations | RTX 4060 Laptop 8 GB ✔ |
| Process RAM | ~1.4 GB RSS for a 1080p run | ✔ |

## Testing

```powershell
pytest            # 46 tests: config, detector (incl. real YOLO inference on a bundled image), tracker,
                  # metrics (hand-computed MOTA/IDF1 cases), pipeline I/O, export contract, CLI exit codes
```

A test-only stub detector is used **only** in isolated pipeline-I/O tests. Demos, benchmarks and the real-inference test use the actual model. CI (GitHub Actions, Ubuntu + Windows, CPU) runs the health check and the full suite.

## Measured results

See **[docs/PERFORMANCE.md](docs/PERFORMANCE.md)**: test machine, metric definitions, per-stage latency, an 11-configuration benchmark (median of 3), COCO128 detection metrics, and what was not measured and why.

![throughput](docs/assets/model_tradeoff.png)

## Limitations

- **No tracking ground truth was evaluated.** MOTA/IDF1/ID-switch code is implemented and unit-tested but has not been run on a labelled benchmark (MOT17's ~5.5 GB download was not fetched). HOTA is not implemented.
- **The COCO128 mAP is optimistic.** COCO128 comes from the training split. Use COCO val2017 or domain data for real accuracy.
- **No re-identification.** IDs reset after scene cuts or occlusions longer than `track_buffer`. On the demo video (multi-shot edit) that gives 277 IDs in 23.5 s.
- Batched inference is not bit-identical to batch 1 (GPU floating-point differences); the gap was measured, see the performance report.
- The webcam path is implemented but was **not** exercised on camera hardware during this build.
- `results.json` holds all frames in memory. For long streams, use `jsonl`.
- Benchmarks come from one laptop GPU; thermals cause roughly ±5% variation between sessions.

## Future improvements

- Evaluate tracking on MOT17/MOT20 and add HOTA via TrackEval.
- Appearance re-ID (BoT-SORT + ReID) to keep IDs across occlusions and cuts.
- TensorRT / ONNX export to remove per-call overhead, the measured bottleneck at batch 1.
- GPU-side preprocessing and hardware video decoding (NVDEC) for 4K streams.
- Fine-tuning on domain data (e.g. aerial imagery, VisDrone) where COCO classes and viewpoints don't fit.

## License

**AGPL-3.0**, required because the project links Ultralytics (AGPL-3.0). Data and model attributions: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

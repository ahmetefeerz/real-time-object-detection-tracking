# Performance & evaluation report

Every number here comes from a run on the machine below. Raw data: [`benchmark_results.json`](benchmark_results.json), [`demo_report.json`](demo_report.json), [`detection_yolo26*.json`](.). To regenerate: see [Reproduce](#reproduce).

## Test machine

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB (driver 621.47) |
| CPU | Intel 12th-gen (family 6 model 151), 12 logical cores |
| RAM | 15.8 GB |
| OS / Python | Windows 11 Pro (26200), Python 3.14.6 |
| Stack | torch 2.11.0+cu128 (CUDA 12.8, cuDNN 9.19), ultralytics 8.4.234, opencv-python 5.1.0 |
| Power | laptop; power source and GPU power mode not recorded |

**Video:** *Bangkok Traffic During Enduring Partners 26*, 1920×1080, 30 FPS, 706 frames (23.5 s), VP9/WebM, public domain. It is a multi-shot B-roll edit with scene cuts, dense traffic, pedestrians and motorcycles.

## Metric definitions

| Metric | Definition |
|---|---|
| **pipeline FPS** | `1000 / mean(total_ms)` over steady-state frames. `total_ms` = time waiting for a decoded frame + detection wall time (pre + infer + post) + tracking + rendering + video-write enqueue |
| **wall-clock FPS** | source frames covered ÷ steady-state wall time (with `frame_stride` > 1 this counts skipped frames as covered) |
| **inference-only FPS** | `1000 / mean(inference_ms)` as reported by Ultralytics (model forward only) |
| steady state | first 10 frames (warm-up) excluded |
| latency p50/p95 | per-frame percentiles over steady-state frames |

## 1. Default configuration on the demo video

`python main.py run --source data/videos/bangkok_traffic.webm --config configs/default.yaml` (yolo26s, CUDA, FP32, imgsz 640, ByteTrack, annotated 1080p video written).

| Measure | Value |
|---|---|
| Frames processed | 706 (696 steady state) |
| **Wall-clock throughput** | **36.2 FPS**, above the source's 30 FPS, so the pipeline keeps up in real time |
| Pipeline FPS (from mean latency) | 37.1 |
| Inference-only FPS | 64.2 |
| End-to-end latency p50 / p95 | 26.3 ms / 34.2 ms |
| Process RSS | 1395 MB |
| CUDA memory peak allocated / reserved | 94 MB / 120 MB |
| Unique track IDs / mean track length | 277 / 30.9 frames |

| Stage (ms) | p50 | p95 | on critical path? |
|---|---|---|---|
| decode (VP9 1080p) | 8.2 | 47.8 | no — background thread; only the wait is on the path |
| preprocess | 1.5 | 2.1 | yes |
| inference | 14.9 | 21.2 | yes |
| postprocess | 2.0 | 3.8 | yes |
| tracking (ByteTrack) | 1.4 | 2.0 | yes |
| render overlay | 4.7 | 5.9 | yes |
| write (enqueue) | 0.02 | 0.02 | yes; encoding (mean 14.7 ms) runs on a background thread |

![per-frame throughput](assets/fps_timeline.png)
![latency per stage](assets/latency_breakdown.png)

**Optimization applied and measured.** The first version wrote the annotated video synchronously. That cost 12.5 ms per frame (p50) and capped wall-clock throughput at **23.6 FPS**. Moving encoding to a bounded background queue (`AsyncVideoWriter`) raised it to **36.0 FPS** on the same video, with identical outputs.

## 2. Configuration benchmark (median of 3 runs)

`python scripts/benchmark.py --source data/videos/bangkok_traffic.webm`. Every row is a full pipeline run with no annotated-video output, so rows compare the analysis path. Each configuration ran 3 times, alternating forward and reverse order, after one untimed warm-up run. CPU rows cover the first 200 frames.

| Configuration | Pipeline FPS (median) | min–max | Inference-only FPS | Latency p95 (ms) | CUDA peak (MB) | COCO128 mAP50-95 |
|---|---|---|---|---|---|---|
| yolo26n · cuda · fp32 · 640 | 48.5 | 48.3–49.3 | 68.7 | 27.6 | 102 | 0.489 |
| **yolo26s · cuda · fp32 · 640 (default)** | **46.6** | 46.0–49.2 | 65.9 | 28.3 | 148 | **0.577** |
| yolo26m · cuda · fp32 · 640 | 43.1 | 42.7–45.5 | 59.4 | 31.8 | 250 | 0.620 |
| yolo26s · cuda · fp16 · 640 | 44.9 | 42.9–46.1 | 62.5 | 30.0 | 143 | not measured |
| yolo26s · cuda · fp32 · 480 | 47.2 | 46.4–49.0 | 65.0 | 28.8 | 182 | not measured |
| yolo26s · cuda · fp32 · 960 | 47.0 | 45.1–47.2 | 70.0 | 28.5 | 257 | not measured |
| yolo26s · cuda · batch 4 | **81.0** | 78.9–82.3 | 257.9* | 25.7* | 170 | 0.577 |
| yolo26s · cuda · stride 2 | 41.4 (75.4 source-frame FPS) | 40.8–41.7 | 65.2 | 33.1 | 130 | 0.577 |
| yolo26s · cuda · synchronous decode | 30.7 | 29.8–31.0 | 71.1 | 64.8 | 167 | 0.577 |
| yolo26n · cpu · fp32 · 640 | 21.7 | 21.6–21.8 | 24.2 | 54.9 | – | 0.489 |
| yolo26s · cpu · fp32 · 640 | 11.1 | 10.5–11.1 | 11.7 | 103.6 | – | 0.577 |

\* With batching, Ultralytics reports per-image time (batch time ÷ 4). The per-frame latency column also divides the batch time evenly. A live frame would actually wait for 3 more frames before inference (~100 ms extra at 30 FPS), which is why live sources always use batch size 1.

![throughput by configuration](assets/model_tradeoff.png)

### What the data shows

1. **At batch size 1 on this GPU, the bottleneck is per-call overhead, not GPU compute.**
   - n, s and m differ by only ~10% in pipeline FPS, and 960 px is as fast as 640 px.
   - In batched validation (batch 16, below) the same models clearly scale: 8.9, 11.6 and 17.8 ms per image.
   - The per-frame cost is therefore dominated by launch, synchronization and Python overhead.
   - That is why **yolo26s is the GPU default**: it gives +0.09 mAP50-95 over n for about 4% fewer FPS.
2. **Batching is the most effective lever for offline files:** 1.7× pipeline throughput (46.6 → 81.0 FPS). Results are close but **not bit-identical**. Compared frame by frame against batch 1:
   - the object count matches in 702 of 706 frames, and the total is 277 IDs in both runs;
   - the exact set of track-ID numbers matches in only 113 frames;
   - matched boxes differ by at most 7.9 px.

   Batched GPU kernels give slightly different floating-point scores. That changes which borderline detections start tracks, and the shift then carries into later ID numbers.
3. **FP16 gives no gain** in this regime (44.9 vs 46.6 FPS, within run-to-run noise), so it stays off by default.
4. **Threaded decoding matters:** VP9 1080p decoding costs 8 ms (p50) and 48 ms (p95). Overlapping it with inference adds +52% (30.7 → 46.6 FPS).
5. **Frame stride 2** covers source frames 1.8× faster but changes results: fewer frames per track give fewer and shorter IDs (192 vs 277). It is a throughput/accuracy trade-off, not a free speed-up.
6. **CPU:** only yolo26n stays near the 30 FPS real-time mark (21.7 FPS). That is why `model: auto` picks n on CPU.

## 3. Detection accuracy (labelled data)

`python main.py eval-detection --data coco128.yaml --model yolo26{n,s,m}.pt` (imgsz 640, batch 16, FP32, CUDA).

| Model | Images / instances | Precision | Recall | mAP50 | mAP50-95 | Inference ms/img (batch 16) |
|---|---|---|---|---|---|---|
| yolo26n | 128 / 929 | 0.734 | 0.549 | 0.652 | 0.489 | 8.9 |
| yolo26s | 128 / 929 | 0.810 | 0.638 | 0.754 | 0.577 | 11.6 |
| yolo26m | 128 / 929 | 0.769 | 0.683 | 0.785 | 0.620 | 17.8 |

> **Caveat:** COCO128 is the first 128 images of COCO **train2017**, which these pretrained weights were trained on. Treat the numbers as a check that the evaluation pipeline works and a relative ranking of model sizes. They are **not** generalization accuracy and are not comparable to published COCO val2017 results. Run `eval-detection` on COCO val2017 (or your own labelled set) for that.

![PR curve yolo26s](assets/eval/yolo26s_coco128_PR_curve.png)

## 4. Tracking accuracy

| Metric | Status on the demo video |
|---|---|
| MOTA, MOTP, ID switches, IDF1 | **unavailable**: the demo video has no ground-truth track annotations |
| HOTA | **unavailable**: not implemented (use TrackEval) |

`main.py eval-tracking --gt gt.txt --pred results_mot.txt [--mot17]` computes CLEAR-MOT and IDF1 against MOTChallenge-format ground truth. The implementation is verified by unit tests against hand-computed cases (`tests/test_metrics.py`).

Qualitative observation (not a metric): 277 IDs over 23.5 s is high for a quantity measure. Most come from the video's scene cuts (every cut starts new tracks) and from short-lived detections of parked vehicles and background objects.

## Reproduce

```powershell
python main.py run --source data/videos/bangkok_traffic.webm --config configs/default.yaml --run-name demo
python scripts/make_demo_assets.py outputs/demo --gif-width 560 --gif-frames 48
for ($m in "n","s","m") { python main.py eval-detection --data coco128.yaml --model "yolo26$m.pt" --out outputs/eval }
python scripts/benchmark.py --source data/videos/bangkok_traffic.webm
```

Laptop GPU clocks vary with temperature and power state. Expect roughly ±5% between sessions, which is why the benchmark reports medians with min–max ranges.

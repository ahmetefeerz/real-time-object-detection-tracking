# Integration interface

The module works on its own. Other systems use only the three surfaces below and never import internal modules.

## 1. Data contract — `rtdt.frame_result` v1.0.0

One record per processed frame. Machine-readable schema: [`schemas/frame_result.schema.json`](../schemas/frame_result.schema.json).

```json
{
  "schema": "rtdt.frame_result",
  "schema_version": "1.0.0",
  "frame_id": 42,
  "timestamp": 1.4,
  "image_dimensions": {"width": 1920, "height": 1080},
  "objects": [
    {
      "frame_id": 42,
      "timestamp": 1.4,
      "object_id": 7,
      "class_id": 2,
      "class_name": "car",
      "confidence": 0.91342,
      "bounding_box": {"x1": 812.4, "y1": 433.0, "x2": 1040.9, "y2": 598.2},
      "image_dimensions": {"width": 1920, "height": 1080}
    }
  ],
  "timings_ms": {"decode": 8.8, "preprocess": 1.5, "inference": 14.6, "postprocess": 2.0, "tracking": 1.4, "render": 4.9, "write": 0.02, "detect_wall": 20.0, "total": 26.6}
}
```

| Field | Meaning |
|---|---|
| `frame_id` | 0-based index in the source stream (frames skipped by `frame_stride` are absent) |
| `timestamp` | seconds since stream start; files: `frame_id / fps`, webcam: monotonic wall-clock |
| `object_id` | persistent ByteTrack ID (≥ 1); `null` when tracking is disabled |
| `bounding_box` | absolute pixels in the original frame, `x1,y1` top-left, `x2,y2` bottom-right |
| `confidence` | detector score in [0, 1] (for tracked objects: score of the matched detection) |

**Versioning rules.** A minor bump only adds optional fields. A major bump may rename or remove fields. Consumers should reject unknown major versions.

**Output files** (per run, in `outputs/<run_name>/`):

| File | Format | Notes |
|---|---|---|
| `results.jsonl` | one `frame_result` per line | streamed while running; the integration format |
| `results.json` | `{schema, schema_version, metadata, frames[]}` | written at the end; holds all frames in memory |
| `results.csv` | one row per object, columns in `rtdt.schema.CSV_COLUMNS` | |
| `results_mot.txt` | MOTChallenge `frame,id,x,y,w,h,conf,-1,-1,-1`, 1-based frames | for `eval-tracking` |
| `report.json` | run status, hardware, latency/FPS stats, memory, track stats | |
| `annotated.mp4`, `*.png` | visual outputs | |

## 2. Python API

```python
from rtdt.config import AppConfig
from rtdt.video_processor import Pipeline, process_frame

report = Pipeline(AppConfig(model="yolo26s.pt", device="auto")).run("video.mp4")   # whole stream

# Single frame. Pass the same tracker on every call so IDs persist.
from rtdt.detector import YoloDetector
from rtdt.tracker import ByteTrackTracker
det, trk = YoloDetector("yolo26s.pt", "cuda:0"), ByteTrackTracker(frame_rate=30)
result = process_frame(det, trk, frame_bgr, frame_id=0, timestamp=0.0)
payload = result.to_dict()       # == one frame_result record
```

## 3. Health check

```
python main.py health            # exit 0 = ok/degraded, 4 = fail
```

Returns JSON with `status` set to `ok`, `degraded` (runs, but CPU only) or `fail`, along with one entry per check: `device`, `cuda`, `model` (runs one real inference), `tracker`, `video_io` and optionally `webcam`.

## CLI exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 2 | invalid configuration / input (e.g. `--conf 3`, unknown class name) |
| 3 | video source missing, empty, corrupted, or webcam unavailable |
| 4 | runtime failure (model load, inference, unmeasurable eval) |

"""Pipeline I/O tests: video errors, export formats and the output contract."""

import csv
import json

import pytest

from rtdt.config import AppConfig
from rtdt.schema import CSV_COLUMNS, SCHEMA_VERSION, BoundingBox
from rtdt.video_processor import Pipeline, VideoSourceError, open_source

from conftest import ROOT, StubDetector

CONTRACT_KEYS = {"frame_id", "timestamp", "object_id", "class_id", "class_name", "confidence", "bounding_box",
                 "image_dimensions"}


def test_missing_video():
    with pytest.raises(VideoSourceError, match="not found"):
        open_source("does/not/exist.mp4")


def test_empty_and_corrupted_video(tmp_path):
    e = tmp_path / "empty.mp4"
    e.write_bytes(b"")
    with pytest.raises(VideoSourceError, match="empty"):
        open_source(str(e))
    c = tmp_path / "corrupt.mp4"
    c.write_bytes(b"\x00\x01garbage" * 500)
    with pytest.raises(VideoSourceError):
        open_source(str(c))
    with pytest.raises(VideoSourceError, match="not a file"):
        open_source(str(tmp_path))


def test_invalid_box_rejected():
    with pytest.raises(ValueError):
        BoundingBox(10, 10, 5, 20)


def _cfg(tmp_path, **kw):
    base = dict(device="cpu", output_dir=str(tmp_path), run_name="t", warmup_frames=2,
                export_formats=["json", "jsonl", "csv", "mot"])
    base.update(kw)
    return AppConfig(**base)


@pytest.mark.parametrize("threaded,batch", [(True, 1), (False, 4)])
def test_pipeline_exports_contract(tmp_path, tiny_video, threaded, batch):
    det = StubDetector(script={5: []})  # frame 5 has no detections
    rep = Pipeline(_cfg(tmp_path, threaded_decode=threaded, batch_size=batch), detector=det).run(str(tiny_video))
    assert rep["status"] == "completed" and rep["performance"]["frames_processed"] == 12
    out = tmp_path / "t"
    doc = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert doc["schema_version"] == SCHEMA_VERSION and len(doc["frames"]) == 12
    assert doc["frames"][5]["objects"] == []
    obj = doc["frames"][0]["objects"][0]
    assert set(obj) == CONTRACT_KEYS
    assert obj["object_id"] == 1 and obj["class_name"] == "person"
    assert obj["image_dimensions"] == {"width": 160, "height": 120}
    assert set(obj["bounding_box"]) == {"x1", "y1", "x2", "y2"}
    lines = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 12 and json.loads(lines[1])["frame_id"] == 1
    rows = list(csv.reader(open(out / "results.csv", encoding="utf-8")))
    assert tuple(rows[0]) == CSV_COLUMNS and len(rows) == 12  # header + 11 frames with one object
    assert (out / "results_mot.txt").read_text().startswith("1,1,")
    assert (out / "annotated.mp4").stat().st_size > 0
    assert (out / "report.json").exists() and (out / "fps_timeline.png").exists()


def test_frame_stride_and_max_frames(tmp_path, tiny_video):
    rep = Pipeline(_cfg(tmp_path, frame_stride=3, export_formats=["json"]), detector=StubDetector()).run(str(tiny_video))
    frames = json.loads((tmp_path / "t" / "results.json").read_text(encoding="utf-8"))["frames"]
    assert [f["frame_id"] for f in frames] == [0, 3, 6, 9]
    assert frames[1]["timestamp"] == pytest.approx(0.3)
    rep = Pipeline(_cfg(tmp_path, run_name="m", max_frames=5, save_video=False), detector=StubDetector()).run(str(tiny_video))
    assert rep["performance"]["frames_processed"] == 5


def test_no_tracking_gives_null_ids(tmp_path, tiny_video):
    Pipeline(_cfg(tmp_path, tracking=False, export_formats=["json"]), detector=StubDetector()).run(str(tiny_video))
    frames = json.loads((tmp_path / "t" / "results.json").read_text(encoding="utf-8"))["frames"]
    assert frames[0]["objects"][0]["object_id"] is None


def test_json_schema_file_matches_contract():
    schema = json.loads((ROOT / "schemas" / "frame_result.schema.json").read_text(encoding="utf-8"))
    obj = schema["$defs"]["object"]
    assert set(obj["required"]) == CONTRACT_KEYS
    assert schema["properties"]["schema_version"]["const"] == SCHEMA_VERSION


def test_cli_exit_codes(tmp_path):
    import main

    assert main.main(["run", "--source", str(tmp_path / "x.mp4"), "--device", "cpu"]) == main.EXIT_SOURCE
    assert main.main(["run", "--source", "x.mp4", "--conf", "3"]) == main.EXIT_CONFIG

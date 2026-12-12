import pytest

from rtdt.config import AppConfig, ConfigError, TrackerConfig


def test_defaults_valid():
    cfg = AppConfig()
    assert cfg.imgsz == 640 and cfg.tracking


@pytest.mark.parametrize(
    "kw",
    [
        {"conf": 0}, {"conf": 1.5}, {"iou": -0.1}, {"imgsz": 100}, {"imgsz": 8192}, {"batch_size": 0},
        {"frame_stride": 0}, {"max_frames": 0}, {"device": "tpu"}, {"model": " "}, {"classes": []},
        {"classes": [-1]}, {"classes": [True]}, {"export_formats": ["xml"]}, {"warmup_frames": -1},
    ],
)
def test_invalid_values_rejected(kw):
    with pytest.raises(ConfigError):
        AppConfig(**kw)


def test_tracker_validation():
    with pytest.raises(ConfigError):
        TrackerConfig(track_low_thresh=0.5, track_high_thresh=0.3)
    with pytest.raises(ConfigError):
        TrackerConfig(track_buffer=0)


def test_unknown_key_rejected():
    with pytest.raises(ConfigError, match="unknown config keys"):
        AppConfig.from_dict({"confidence": 0.3})


def test_yaml_load_and_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("conf: 0.4\ntracker:\n  track_buffer: 60\n", encoding="utf-8")
    cfg = AppConfig.load(p, {"imgsz": 320, "conf": None, "tracker": {"match_thresh": 0.7}})
    assert cfg.conf == 0.4 and cfg.imgsz == 320
    assert cfg.tracker.track_buffer == 60 and cfg.tracker.match_thresh == 0.7


def test_missing_and_malformed_yaml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        AppConfig.load(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("conf: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        AppConfig.load(bad)


def test_repo_default_config_loads():
    from pathlib import Path

    cfg = AppConfig.load(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    assert set(cfg.export_formats) == {"json", "jsonl", "csv", "mot"}

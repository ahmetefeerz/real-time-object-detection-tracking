import numpy as np
import pytest

from rtdt.config import ConfigError
from rtdt.detector import Detections, resolve_class_filter

from conftest import bundled_image, weights_available

NAMES = {0: "person", 1: "bicycle", 2: "car"}


def test_detections_validation():
    d = Detections([[0, 0, 10, 10]], [0.5], [2])
    assert len(d) == 1 and d.xyxy.dtype == np.float32 and d.cls.dtype == np.int64
    with pytest.raises(ValueError, match="inconsistent"):
        Detections([[0, 0, 10, 10]], [0.5, 0.6], [2])
    with pytest.raises(ValueError, match="non-finite"):
        Detections([[0, 0, np.nan, 10]], [0.5], [2])
    with pytest.raises(ValueError, match="confidence"):
        Detections([[0, 0, 10, 10]], [1.5], [2])


def test_empty_detections():
    d = Detections.empty()
    assert len(d) == 0 and d.xyxy.shape == (0, 4)


def test_class_filter_resolution():
    assert resolve_class_filter(None, NAMES) is None
    assert resolve_class_filter(["Car", 0, "1"], NAMES) == [0, 1, 2]
    with pytest.raises(ConfigError):
        resolve_class_filter(["tank"], NAMES)
    with pytest.raises(ConfigError):
        resolve_class_filter([9], NAMES)


@pytest.mark.model
def test_real_yolo_on_bundled_image():
    """Real inference (no mocks) on the bus image shipped with Ultralytics."""
    w = weights_available("yolo26n.pt")
    if w is None:
        pytest.skip("weights/yolo26n.pt not present")
    import cv2

    from rtdt.detector import YoloDetector

    det = YoloDetector(str(w), "cpu", conf=0.4, classes=["person", "bus"])
    img = cv2.imread(str(bundled_image("bus.jpg")))
    (d,) = det.detect([img])
    names = {det.names[int(c)] for c in d.cls}
    assert len(d) >= 3 and names <= {"person", "bus"} and "person" in names
    h, w_ = img.shape[:2]
    assert (d.xyxy[:, [0, 2]] >= -1).all() and (d.xyxy[:, [0, 2]] <= w_ + 1).all()
    assert (d.xyxy[:, [1, 3]] <= h + 1).all() and (d.conf >= 0.4).all()
    # Boş kare: hiç tespit olmamalı ve hata vermemeli.
    (e,) = det.detect([np.zeros_like(img)])
    assert len(e) == 0
    with pytest.raises(ValueError):
        det.detect([np.zeros((10, 10), np.uint8)])

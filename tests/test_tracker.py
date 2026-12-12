import numpy as np

from rtdt.detector import Detections
from rtdt.tracker import ByteTrackTracker, Track


def _det(rows):
    if not rows:
        return Detections.empty()
    a = np.asarray(rows, dtype=np.float32)
    return Detections(a[:, :4], a[:, 4], a[:, 5])


def test_empty_frames_do_not_crash():
    t = ByteTrackTracker()
    for _ in range(3):
        assert t.update(Detections.empty()) == []


def test_output_structure_and_persistent_ids():
    t = ByteTrackTracker()
    ids_a, ids_b = set(), set()
    for i in range(15):
        out = t.update(_det([(10 + 2 * i, 10, 60 + 2 * i, 90, 0.9, 0), (200, 50 - i, 260, 140 - i, 0.85, 2)]))
        assert all(isinstance(x, Track) for x in out)
        for tr in out:
            assert tr.track_id >= 1 and 0 <= tr.det_index < 2 and 0 <= tr.conf <= 1
            x1, y1, x2, y2 = tr.xyxy
            assert x2 > x1 and y2 > y1
            (ids_a if tr.cls == 0 else ids_b).add(tr.track_id)
    assert len(ids_a) == 1 and len(ids_b) == 1 and ids_a != ids_b


def test_track_survives_short_occlusion():
    t = ByteTrackTracker()
    for i in range(5):
        (first,) = t.update(_det([(10 + i, 10, 60 + i, 90, 0.9, 0)]))
    for _ in range(3):
        t.update(Detections.empty())
    out = t.update(_det([(18, 10, 68, 90, 0.9, 0)]))
    assert [x.track_id for x in out] == [first.track_id]


def test_reset_restarts_ids():
    t = ByteTrackTracker()
    t.update(_det([(0, 0, 10, 10, 0.9, 0)]))
    t.reset()
    (tr,) = t.update(_det([(0, 0, 10, 10, 0.9, 0)]))
    assert tr.track_id == 1

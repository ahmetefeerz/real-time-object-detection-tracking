import numpy as np
import pytest

from rtdt.metrics import TimingStats, evaluate_detection, evaluate_tracking, iou_matrix, load_mot, preprocess_mot17, write_mot


def box(tid, x, y=0, w=10, h=10, c=1.0, cls=1, vis=1.0):
    return (tid, x, y, x + w, y + h, c, cls, vis)


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)


def test_perfect_tracking():
    gt = {f: [box(1, f), box(2, 50 + f)] for f in range(1, 11)}
    r = evaluate_tracking(gt, gt)
    assert r["MOTA"] == 1.0 and r["IDF1"] == 1.0 and r["ID_switches"] == 0 and r["MOTP_mean_iou"] == 1.0


def test_hand_computed_id_switch():
    # GT id 1 in 4 frames; hyp switches from id 7 to id 9 at frame 3; frame 4 missed; 1 FP.
    gt = {f: [box(1, 0)] for f in (1, 2, 3, 4)}
    hyp = {1: [box(7, 0)], 2: [box(7, 0)], 3: [box(9, 0), box(5, 100)], 4: []}
    r = evaluate_tracking(gt, hyp)
    assert (r["TP"], r["FN"], r["FP"], r["ID_switches"]) == (3, 1, 1, 1)
    assert r["MOTA"] == pytest.approx(1 - (1 + 1 + 1) / 4)
    # IDF1: best identity mapping 1->7 gives IDTP=2; num_gt=4, num_hyp=4.
    assert r["IDTP"] == 2 and r["IDF1"] == pytest.approx(2 * 2 / 8)
    assert r["HOTA"]["status"] == "unavailable"


def test_no_ground_truth_is_unavailable():
    r = evaluate_tracking({}, {1: [box(1, 0)]})
    assert r["status"] == "unavailable"


def test_mot_roundtrip(tmp_path):
    p = tmp_path / "r.txt"
    write_mot(p, [(1, 3, 10, 20, 40, 80, 0.9)])
    d = load_mot(p)
    (row,) = d[1]
    assert row[0] == 3 and row[1:5] == pytest.approx((10, 20, 40, 80))
    bad = tmp_path / "bad.txt"
    bad.write_text("1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_mot(bad)
    with pytest.raises(FileNotFoundError):
        load_mot(tmp_path / "missing.txt")


def test_mot17_preprocessing_drops_distractor_matches():
    gt = {1: [box(1, 0, cls=1), box(2, 100, cls=8), box(3, 200, c=0, cls=1)]}
    hyp = {1: [box(10, 0), box(11, 100), box(12, 200), box(13, 300)]}
    g, h = preprocess_mot17(gt, hyp)
    assert [r[0] for r in g[1]] == [1]
    assert sorted(r[0] for r in h[1]) == [10, 13]


def test_timing_stats_excludes_warmup():
    s = TimingStats(warmup=2)
    s.start()
    for v in (100, 100, 10, 10, 10):
        s.add({"total": v, "inference": v / 2})
    out = s.summary()
    assert out["steady_state_frames"] == 3 and out["warmup_frames_excluded"] == 2
    assert out["avg_fps_pipeline"] == pytest.approx(100.0)
    assert out["latency_ms"]["total"]["p95"] == pytest.approx(10.0)


def test_detection_eval_without_ground_truth(tmp_path):
    r = evaluate_detection("yolo26n.pt", tmp_path / "missing.yaml", "cpu")
    assert r["status"] == "unavailable" and "not found" in r["reason"]

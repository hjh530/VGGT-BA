"""Retrieval proposals never become verified observation edges automatically."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from utils.global_v2.loops import main, select
from utils.global_v2.matching import read_list


def test_independent_nms_and_topk(tmp_path):
    names = [f"{i}.png" for i in range(55)]
    scores = np.eye(55)
    scores[0, 1:] = scores[1:, 0] = np.linspace(0.999, 0.80, 54)
    times = [0.0] + list(6 + np.arange(42) * 0.02) + list(8 + np.arange(12) * 2.0)
    meta = dict(views=[dict(name=n, timestamp=t) for n, t in zip(names, times)][::-1])
    data, manifest = tmp_path / "scores.npz", tmp_path / "views.json"
    out = tmp_path / "loops"
    np.savez(data, image_names=names, similarity=scores, source="synthetic")
    manifest.write_text(json.dumps(meta))
    main(["--manifest", str(manifest), "--similarity", str(data), "--output", str(out)])
    pairs = read_list(out / "pairs.txt", names)
    assert pairs == {(0, j) for j in range(1, 40)}
    windows = json.loads((out / "window_candidates.json").read_text())
    assert len(windows) == 10
    assert windows[0]["images"] == names[:2]
    assert windows[1]["images"] == [names[0], names[43]]
    assert "witness" not in windows[1]
    report = json.loads((out / "retrieval.json").read_text())
    assert report["policy"] == "single_camera"
    assert report["source"] == "synthetic"


def test_time_and_score_thresholds_strict_and_manifest_order_ignored():
    names = ["a", "b", "c", "d"]
    views = [dict(name=n, timestamp=t) for n, t in zip(names, [0.0, 5.0, 6.0, 7.0])]
    scores = np.eye(4)
    scores[0, 1:] = scores[1:, 0] = [1.0, 0.75, 0.75001]
    pairs, _ = select(scores, names, dict(views=views[::-1]))
    assert [p["images"] for p in pairs] == [["a", "d"]]
    views[0].pop("timestamp")
    with pytest.raises(ValueError, match="timestamp"):
        select(scores, names, dict(views=views))


def _rig():
    cal = {}
    for sensor, angle in [("front", 0.0), ("side", 90.0), ("rear", 180.0), ("up", 0.0)]:
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler(
            "x" if sensor == "up" else "y", 90 if sensor == "up" else angle, degrees=True
        ).as_matrix()
        cal[sensor] = T.tolist()
    views = [
        dict(name=f"{sensor}_{k}", sensor_id=sensor, device_id="rig", body_id=k, timestamp=float(k) * 10)
        for k in (0, 1)
        for sensor in cal
    ]
    return [v["name"] for v in views], dict(views=views, rig=dict(T_CB=cal, up_sensors=["up"]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rig_witness_threshold_direction_and_upward_exclusion(dtype):
    names, manifest = _rig()
    scores = np.eye(8, dtype=dtype)
    scores[0, 4] = scores[4, 0] = 0.91
    scores[1, 5] = scores[5, 1] = 0.60  # exact threshold
    scores[3, 7] = scores[7, 3] = 0.97  # upward
    scores[1, 6] = scores[6, 1] = 0.70  # perpendicular
    scores[0, 5] = scores[5, 0] = 0.68  # main sensor reused
    assert select(scores, names, manifest) == ([], [])
    scores[1, 5] = scores[5, 1] = 0.61
    pairs, windows = select(scores, names, manifest)
    assert len(pairs) == len(windows) == 1
    assert pairs[0]["images"] == ["front_0", "front_1"]
    assert pairs[0]["witness"] == ["side_0", "side_1"]
    assert pairs[0]["direction_error_deg"] == pytest.approx(0.0, abs=1e-6)


def test_invalid_retrieval_inputs():
    names, manifest = _rig()
    scores = np.eye(8)
    scores[1, 3] = 0.9
    with pytest.raises(ValueError, match="symmetric"):
        select(scores, names, manifest)
    del manifest["rig"]["up_sensors"]
    with pytest.raises(ValueError, match="up_sensors"):
        select(scores, names, manifest)
    del manifest["rig"]
    with pytest.raises(ValueError, match="calibration"):
        select(scores, names, manifest)

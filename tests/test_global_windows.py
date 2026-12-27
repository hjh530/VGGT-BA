"""Synthetic checks for repeated views in multiple coordinate systems."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from utils.global_v2.windows import main, stitch


def _write_case(root, *, inconsistency=0.0, empty=False):
    rng = np.random.default_rng(9)
    h, w = 32, 40
    R = Rotation.from_rotvec(rng.normal(size=(6, 3)) * 0.15).as_matrix()
    C = rng.normal(size=(6, 3))
    Z = rng.uniform(2.0, 5.0, size=(6, h, w))
    K = np.array([[40.0, 0.0, 20.0], [0.0, 42.0, 16.0], [0.0, 0.0, 1.0]])
    windows = [[0, 1, 2], [2, 3, 4], [4, 5, 0]]
    scales = [1.0, 2.0, 0.4]
    angles = [0.0, 10.0, -40.0]
    paths = []
    for i, rows in enumerate(windows):
        Q = Rotation.from_euler("z", angles[i], degrees=True).as_matrix()
        t = np.array([i * 0.2, -i * 0.5, i * 0.3])
        rots = R[rows] @ Q
        centers = ((C[rows] - t) @ Q) / scales[i]
        if i == 2:
            centers[-1, 0] += inconsistency
        trans = -(rots @ centers[..., None])
        depth = Z[rows].copy() / scales[i]
        mask = np.ones_like(depth, dtype=bool)
        confidence = np.ones_like(depth)
        if i == 1:
            depth[0, :8] *= 3.0  # coherent outliers
            mask[1, 0, 0] = False
            confidence[1, 0, 1] = 0.01
        if i == 2:
            mask[0, :29, :] = False  # only 120 valid, enough if masked first
            depth[0, :29, :] = 0.0
        if empty and i == 1:
            mask[:] = False
        path = root / f"window{i}.npz"
        np.savez_compressed(
            path,
            image_names=[f"{row}.png" for row in rows],
            extrinsics=np.concatenate([rots, trans], axis=2)[None],
            intrinsics=np.tile(K, (1, len(rows), 1, 1)),
            depth=depth[None, ..., None],
            depth_conf=confidence[None],
            valid_mask=mask[None],
        )
        paths.append(path)
    return paths, R, C, Z


def test_stitch_includes_true_loop_and_consistent_w2c_and_z(tmp_path):
    paths, R, C, Z = _write_case(tmp_path)
    links = tmp_path / "links.json"
    links.write_text(json.dumps([{"kind": "loop", "i": 2, "j": 0, "images": ["0.png"]}]))
    output = tmp_path / "stitched"
    main(
        [
            "--windows",
            *map(str, paths),
            "--output",
            str(output),
            "--links",
            str(links),
            "--samples",
            "80",
            "--min_inliers",
            "30",
            "--min_conf",
            "0.2",
        ]
    )
    report = json.loads((output / "stitch.json").read_text())
    assert report["solver"]["fixed_window"] == 0
    assert [e["kind"] for e in report["edges"]] == ["adjacent", "loop", "adjacent"]
    assert report["edges"][0]["inliers"] < 80
    assert report["edges"][2]["inliers"] == 80
    assert report["edges"][2]["support"][0]["eligible"] == 120
    np.testing.assert_allclose([v["scale"] for v in report["windows"]], [1.0, 2.0, 0.4])
    with np.load(output / "predictions.npz") as data:
        assert list(data["image_names"]) == [f"{i}.png" for i in range(6)]
        ext = data["extrinsics"][0]
        np.testing.assert_allclose(ext[:, :3, :3], R, atol=1e-10)
        np.testing.assert_allclose(-(R.transpose(0, 2, 1) @ ext[:, :, 3:])[..., 0], C, atol=1e-10)
        Z[3, 0, :2] = 0.0
        np.testing.assert_allclose(data["depth"][0, ..., 0], Z, rtol=1e-6)
        np.testing.assert_array_equal(data["depth_conf"][0, 3, 0, :2], [0.0, 0.0])
    with pytest.raises(FileExistsError):
        stitch(paths, output)


def test_loop_changes_joint_solution(tmp_path):
    paths, *_ = _write_case(tmp_path, inconsistency=0.03)
    links = tmp_path / "links.json"
    links.write_text(json.dumps([{"kind": "loop", "i": 0, "j": 2}]))
    report = stitch(paths, tmp_path / "joint", links=links)
    solver = report["solver"]
    assert solver["final_cost"] < solver["initial_cost"]
    assert solver["nfev"] > 1
    np.testing.assert_array_equal(report["windows"][0]["Q"], np.eye(3))
    assert all(e["joint_rms"] > 1e-5 for e in report["edges"])


def test_no_valid_overlap_refuses_publish_and_budget_guard(tmp_path):
    paths, *_ = _write_case(tmp_path, empty=True)
    with pytest.raises(ValueError, match="Disconnected"):
        stitch(paths, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    with pytest.raises(MemoryError):
        stitch(paths, tmp_path / "out", memory_mb=1)
    assert not (tmp_path / "out").exists()


def test_loop_cannot_invent_correspondence(tmp_path):
    paths, *_ = _write_case(tmp_path)
    links = tmp_path / "links.json"
    links.write_text(json.dumps([{"kind": "loop", "i": 0, "j": 2, "images": ["1.png"]}]))
    with pytest.raises(ValueError, match="absent"):
        stitch(paths, tmp_path / "out", links=links)

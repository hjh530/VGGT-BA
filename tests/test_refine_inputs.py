"""Checks for reading immutable sparse models and constructing depth anchors."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from utils import colmap
from utils.global_v2.depth_refinement import inputs
from utils.global_v2.scene import sha


def _scene(root, count=4):
    # Prediction order, registration order and external IDs are deliberately different.
    (root / "images").mkdir()
    model = root / "model"
    model.mkdir()
    names = np.array(["b.png", "missing.png", "a.png", "d.png", "c.png"])
    for name in names:
        Image.new("RGB", (64, 48)).save(root / "images" / name)
    np.savez(
        root / "predictions.npz",
        image_names=names,
        depth=np.full((1, 5, 24, 32, 1), 2.0, dtype=np.float32),
        depth_conf=np.full((1, 5, 24, 32), 4.0, dtype=np.float32),
        confidence_mode="omega",
        intrinsics=np.tile(np.eye(3), (1, 5, 1, 1)),
        extrinsics=np.tile(np.eye(4)[:3], (1, 5, 1, 1)),
    )
    cameras = {
        1: colmap.Camera(1, "PINHOLE", 64, 48, np.array([52.0, 50.0, 32.0, 24.0]))
    }
    ids = np.array([700, 39, 47, 82])[:count]
    xyz = np.array([[x, 0, 4] for x in (-0.3, 0, 0.3)])
    points = {
        k + 71: colmap.Point3D(
            k + 71, x, np.zeros(3, np.uint8), 0.4, ids, np.full(count, k)
        )
        for k, x in enumerate(xyz)
    }
    images = {}
    for k, (iid, name) in enumerate(zip(ids, names[[4, 2, 0, 3]])):
        t = np.array([0.4 * k - 0.6, 0, 0])
        uv = (xyz[:, :2] + t[:2]) * [52.0, 50.0] / 4 + [32.0, 24.0]
        images[iid] = colmap.Image(
            iid, np.array([1.0, 0.0, 0.0, 0.0]), t, 1, name, uv, np.array(list(points))
        )
    colmap.write_model(cameras, images, points, str(model), ext=".bin")
    return SimpleNamespace(
        scene=root,
        model=model,
        manifest=None,
        confidence="auto",
        memory_mb=256,
        neighbors=1,
    )


def test_subset_anchors_use_model_geometry_and_calibrated_depth(tmp_path):
    args = _scene(tmp_path)
    before = {p: sha(p) for p in tmp_path.rglob("*") if p.is_file()}
    data, summary = inputs.prepare(args)
    assert before == {p: sha(p) for p in tmp_path.rglob("*") if p.is_file()}
    assert summary["unregistered_names"] == ["missing.png"]
    assert data["names"].tolist() == ["b.png", "a.png", "d.png", "c.png"]
    np.testing.assert_array_equal(
        data["K"][0], [[26, 0, 15.5], [0, 25, 11.5], [0, 0, 1]]
    )
    np.testing.assert_allclose(data["C"][:, 0], [-0.2, 0.2, -0.6, 0.6])
    np.testing.assert_array_equal(data["edges"], [[0, 1], [1, 0], [2, 1], [3, 1]])
    assert np.all(data["raw"] == 2) and np.all(data["scales"] == 2)
    assert np.all(data["conf"] == 0.75)
    anchors = data["anchors"]
    assert anchors.shape == (12, 6)
    np.testing.assert_allclose(anchors[1], [0, 16.8, 11.5, 4, 0.75, 72])
    assert summary["views"][0]["median_log_ratio"] == 0
    (args.model / "images.bin").write_bytes(b"modified")
    with pytest.raises(ValueError, match="input files changed"):
        inputs.check_sources(args, summary)


def test_no_four_view_anchors_keeps_scales_and_hashes_masks(tmp_path):
    args = _scene(tmp_path, 3)
    mask = tmp_path / "mask.png"
    Image.new("L", (64, 48), 0).save(mask)
    names = np.load(tmp_path / "predictions.npz")["image_names"]
    args.manifest = tmp_path / "manifest.json"
    views = [dict(name=n) for n in names]
    views[0]["mask"] = mask.name
    args.manifest.write_text(json.dumps(dict(views=views)))
    data, summary = inputs.prepare(args)
    assert data["anchors"].shape == (0, 6) and not data["valid"][0].any()
    assert summary["calibrated"] == 3 and summary["points_after_geometry"] == 0
    Image.new("L", (64, 48), 255).save(mask)
    with pytest.raises(ValueError, match="input files changed"):
        inputs.check_sources(args, summary)


def test_refuses_stale_model_or_wrong_prediction(tmp_path):
    args = _scene(tmp_path)
    path = args.model / "run.json"
    path.write_text(json.dumps({"output_checksums": {"images.bin": "stale"}}))
    with pytest.raises(ValueError, match="Model checksum"):
        inputs.prepare(args)
    path.write_text(json.dumps({"predictions_sha256": "stale"}))
    with pytest.raises(ValueError, match="Frozen input checksum"):
        inputs.prepare(args)


def test_calibration_and_depth_transform_use_registered_subset(tmp_path):
    args = _scene(tmp_path)
    k = np.tile([[52, 0, 32], [0, 50, 24], [0, 0, 1]], (5, 1, 1))
    k[1, 0, 0] = 80  # missing.png is not registered
    (tmp_path / "prediction.json").write_text(
        json.dumps({"K_native_colmap": k.tolist()})
    )
    data, _ = inputs.prepare(args)
    run = dict(names=data["names"].tolist(), A_depth=data["Ad"].tolist())
    run["A_depth"][2][0][2] += 0.5
    (args.model / "run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="A_depth"):
        inputs.prepare(args)

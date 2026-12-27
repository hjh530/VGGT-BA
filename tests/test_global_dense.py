"""Densification must consume a fixed model, including cameras and sparse IDs."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from utils import colmap
from utils.global_v2 import dense
from utils.global_v2.scene import Scene, calibration, project, sha


def _example(root):
    (root / "images").mkdir()
    model = root / "sparse"
    model.mkdir()
    # Intentionally unrelated to the sparse model. These values must never
    # supply a pose or focal length to densification.
    names = ["right.png", "center.png", "left.png"]
    K = np.tile([[11.0, 0.0, 16.0], [0.0, 11.0, 12.0], [0.0, 0.0, 1.0]], (1, 3, 1, 1))
    T = np.tile(np.eye(4)[:3], (1, 3, 1, 1))
    z = np.full((1, 3, 24, 32, 1), 4.0, dtype=np.float32)
    z[0, 0] *= 2.0
    z[0, 2] *= 0.5
    # Synthetic occlusion and empty space, away from sparse landmarks.
    z[0, 1, :4, 4:12] = 2.0
    z[0, 1, :4, 18:26] = 8.0
    np.savez(root / "predictions.npz", image_names=names, depth=z, intrinsics=K, extrinsics=T)
    cameras = {
        7: colmap.Camera(7, "PINHOLE", 64, 48, np.array([52.0, 50.0, 32.0, 24.0])),
        13: colmap.Camera(13, "SIMPLE_RADIAL", 64, 48, np.array([52.0, 32.0, 24.0, 0.05])),
        88: colmap.Camera(88, "SIMPLE_PINHOLE", 64, 48, np.array([52.0, 32.0, 24.0])),
    }
    X = np.array([[x, y, 4.0] for x in [-0.6, 0.0, 0.6] for y in [-0.5, 0.5]])
    image_ids = np.array([143, 98, 32])
    points = {
        i + 11: colmap.Point3D(i + 11, xyz, np.zeros(3, np.uint8), 0.01, image_ids, np.full(3, i))
        for i, xyz in enumerate(X)
    }
    images = {}
    for i, (iid, cid) in enumerate(zip(image_ids, cameras)):
        image = Image.new("RGB", (64, 48), (i * 100, 0, 2))
        image.save(root / "images" / names[i])
        t = np.array([float(i - 1) * 0.5, 0.0, 0.0])
        uv = project(*calibration(cameras[cid]), X + t)
        images[iid] = colmap.Image(
            iid, np.array([1.0, 0.0, 0.0, 0.0]), t, cid, names[i], uv, np.array(list(points))
        )
    colmap.write_model(cameras, images, points, str(model), ext=".bin")
    args = SimpleNamespace(
        scene=root,
        manifest=None,
        memory_mb=256,
        sp_res=1600,
        confidence="none",
        score_scale=1.0,
        intrinsics_model=None,
    )
    return Scene(args), model


def test_cli_uses_exported_model_and_checks_neighbors(tmp_path):
    scene, model = _example(tmp_path)
    expected = {p.name: sha(p) for p in model.iterdir()}
    out = tmp_path / "dense"
    out.mkdir()
    dense.main(
        ["--scene", str(tmp_path), "--sparse_model", str(model), "--output", str(out), "--stride", "1"]
    )
    assert expected == {p.name: sha(p) for p in model.iterdir()}
    stats = json.loads((out / "dense.json").read_text())
    assert stats["units"] == "model"
    assert stats["sparse_sha256"] == expected
    views = {v["image_id"]: v for v in stats["views"]}
    assert views[32]["depth_scale"] == pytest.approx(2.0)
    assert views[143]["depth_scale"] == pytest.approx(0.5)
    assert views[98]["depth_scale"] == pytest.approx(1.0)
    assert views[143]["occluded_projections"] > 0
    assert views[143]["free_space_conflicts"] > 0
    with (out / "dense.ply").open("rb") as stream:
        header = dense._header(stats["dense_samples"])
        assert stream.read(len(header)) == header
        samples = np.fromfile(stream, dtype=dense._VERTEX)
    assert len(samples) == stats["dense_samples"] > 0
    assert np.all(samples["consistent_views"] >= 1)
    assert set(samples["source_image_id"]) == set(views)
    np.testing.assert_allclose(samples["xyz"][:, 2], 4.0)
    selected = samples[samples["source_image_id"] == 143]
    expected_x = ((selected["depth_x"] + 0.5) * 2.0 - 32.0) / 52.0 * 4.0 + 0.5
    np.testing.assert_allclose(selected["xyz"][:, 0], expected_x)
    assert np.all(selected["rgb"] == [0, 0, 2])
    with pytest.raises(FileExistsError):
        dense.densify(scene, model, out)


def test_invalid_depth_or_memory_budget_never_publishes(tmp_path):
    scene, model = _example(tmp_path)
    out = tmp_path / "failed"
    scene.depth.fill(np.nan)
    with pytest.raises(ValueError, match="depth-scale"):
        dense.densify(scene, model, out)
    assert not out.exists()
    scene.limit = 1
    with pytest.raises(MemoryError):
        dense.densify(scene, model, out)
    assert not out.exists()


def test_occlusions_cannot_vote_and_contradicted_samples_are_rejected(tmp_path):
    scene, _ = _example(tmp_path)
    x = np.array([[0.0, 0.0, z] for z in (4.0, 6.0, 2.0, -1.0)])
    frame = dict(index=1, R=np.eye(3), C=np.zeros(3), K=scene.K[1], k=0.0, scale=1.0)
    stats = dict(valid_projections=0, occluded_projections=0, free_space_conflicts=0)
    support, keep = dense._consistency(scene, [frame], x, 0.05, stats)
    assert list(keep) == [True, False, False, False]
    assert list(support) == [1, 0, 0, 0]
    assert stats == dict(valid_projections=3, occluded_projections=1, free_space_conflicts=1)
    support, keep = dense._consistency(scene, [frame, dict(frame, scale=0.5)], x, 0.05, stats)
    assert support[2] == 1 and not keep[2]
    assert support[0] == 1 and keep[0]

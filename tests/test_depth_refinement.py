"""Affine regression and standalone publication on frozen binary inputs."""

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from test_refine_inputs import _scene
from utils import colmap
from utils.global_v2.depth_refinement import affine, inputs
from utils.global_v2.depth_refinement.__main__ import main, parse_args
from utils.global_v2.scene import sha


@pytest.mark.parametrize("inverse", [False, True])
def test_affine_known_parameters_and_invalid_pixels(inverse):
    x = np.linspace(1, 4, 32)
    valid = np.ones((16, 32), dtype=bool)
    valid[0] = False
    z = np.where(valid, x, 0)
    expected = x / (0.92 + 0.04 * x) if inverse else 0.92 * x + 0.04
    obs = np.column_stack(
        (
            np.zeros_like(x),
            np.arange(len(x)),
            np.full_like(x, 3),
            expected,
            np.ones_like(x),
            np.arange(len(x)),
        )
    )
    data = dict(raw=z[None] / 2, scales=[2.0], valid=valid[None], anchors=obs)
    depth, ab, status = affine.refine(data, inverse=inverse)
    assert status == ["ok"] and not depth[0, 0].any()
    np.testing.assert_allclose(ab[0], [0.92, 0.04], atol=1e-6)
    np.testing.assert_allclose(depth[0, 3], expected, atol=1e-6)
    _, regularized, _ = affine.refine(data, inverse=inverse, regularize=True)
    assert np.isfinite(regularized).all()
    data["anchors"] = obs[:2]
    fallback, ab, status = affine.refine(data, inverse=inverse)
    assert status == ["too_few_anchors"]
    np.testing.assert_allclose(fallback[0], z)


def _args(root):
    return [
        "--scene",
        str(root),
        "--sparse_model",
        str(root / "model"),
        "--output",
        str(root / "out"),
    ]


def test_cli_default_fixed_scale_and_immutable_inputs(tmp_path):
    _scene(tmp_path)
    before = {p: sha(p) for p in tmp_path.rglob("*") if p.is_file()}
    main(_args(tmp_path))
    assert all(sha(p) == value for p, value in before.items())
    path = tmp_path / "out"
    run = json.loads((path / "depth.json").read_text())
    assert run["method"] == "affine" and run["scale_fallbacks"] == 4
    assert run["depth_sha256"] == sha(path / "depth.npz")
    with np.load(path / "depth.npz", allow_pickle=False) as d:
        assert d["image_names"].tolist() == ["b.png", "a.png", "d.png", "c.png"]
        assert d["depth"].shape == (4, 24, 32) and d["valid"].all()
        assert np.all(d["depth"] == 4.0) and np.all(d["scales"] == 2.0)
    with pytest.raises(FileExistsError):
        main(_args(tmp_path))


def test_failed_publication_and_scale_only(tmp_path):
    _scene(tmp_path, 3)
    with pytest.raises(ValueError, match="No valid SfM"):
        main(_args(tmp_path))
    assert not (tmp_path / "out").exists()
    main(_args(tmp_path) + ["--method", "scale"])
    assert (tmp_path / "out" / "depth.npz").is_file()


@pytest.mark.parametrize("method,size", [("grid", 16), ("joint", 32)])
def test_cli_cpu_grid_exports(method, size, tmp_path):
    _scene(tmp_path)
    main(_args(tmp_path) + ["--method", method, "--device", "cpu", "--steps", "2"])
    path = tmp_path / "out"
    stats = json.loads((path / "depth.json").read_text())["optimizer"]
    assert stats["steps"] == 2 and bool(stats["pair_samples"]) == (method == "joint")
    with np.load(path / "depth.npz", allow_pickle=False) as d:
        assert d["log_grid"].shape == (4, size, size)
        np.testing.assert_allclose(d["depth"], 4.0, atol=1e-5)


@pytest.mark.parametrize(
    "flags",
    [
        ["--grid", "32"],
        ["--four_param_init"],
        ["--method", "four_param", "--steps", "3"],
        ["--holdout_mod", "1"],
        ["--method", "joint", "--regularize"],
        ["--neighbors", "2"],
        ["--method", "grid", "--steps", "0"],
    ],
)
def test_reject_unused_switches(flags):
    with pytest.raises(SystemExit):
        parse_args(["--scene", "a", "--sparse_model", "b", "--output", "c", *flags])


def test_four_param_fallback_does_not_require_grid_anchors(tmp_path):
    _scene(tmp_path, 3)
    main(_args(tmp_path) + ["--method", "four_param"])
    run = json.loads((tmp_path / "out/depth.json").read_text())
    assert run["anchors"] == 0 and run["scale_fallbacks"] == 3
    with np.load(tmp_path / "out/depth.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["depth"], 4.0)
        np.testing.assert_array_equal(z["theta"], np.zeros((3, 4)))
        np.testing.assert_array_equal(z["d_ref"], 4.0)


def test_four_param_joint_training_split_and_depth_round_trip(tmp_path):
    args = _scene(tmp_path)
    # Non-planar calibration target sampled from a curved surface with a
    # horizontal inverse-depth bias. Prediction and model scales differ by ~2.
    with np.load(tmp_path / "predictions.npz") as f:
        pred = dict(f)
    profile = 2 + 0.1 * np.cos(np.arange(24) / 3)
    pred["depth"][0, :, :, :, 0] = profile[:, None]
    np.savez(tmp_path / "predictions.npz", **pred)
    cameras, images, _ = colmap.read_model(str(args.model), ext=".bin")
    x, y = np.meshgrid(np.linspace(-0.28, 0.28, 6), np.arange(3, 22, 3))
    z = 2 * profile[y] / (1 + 0.05 * x * profile[y] / 2)
    xyz = np.column_stack([(x * z).ravel(), ((y - 11.5) * z / 25).ravel(), z.ravel()])
    pids = np.arange(1, len(xyz) + 1)
    points = {
        pid: colmap.Point3D(
            pid,
            v,
            np.zeros(3, np.uint8),
            0.1,
            np.array(list(images)),
            np.full(len(images), pid - 1),
        )
        for pid, v in zip(pids, xyz)
    }
    for iid, im in images.items():
        cam = xyz + im.tvec
        xy = cam[:, :2] / cam[:, 2:] * [52, 50] + [32, 24]
        images[iid] = im._replace(xys=xy, point3D_ids=pids)
    colmap.write_model(cameras, images, points, str(args.model), ext=".bin")
    cli = _args(tmp_path) + ["--holdout_mod", "5"]
    opts = parse_args(cli + ["--method", "four_param"])
    data, meta = inputs.prepare(opts)
    assert meta["held_out_points"] == 8
    assert meta["scale_fallbacks"] == 0
    assert (data["anchors"][:, 5] % 5 != 0).all()
    for view in meta["views"]:
        assert view["scale_samples"] == view["four_param"]["train"] == 34
    main(cli + ["--method", "four_param"])
    dest = tmp_path / "combined"
    main(
        [str(dest) if x == str(tmp_path / "out") else x for x in cli]
        + ["--method", "joint", "--four_param_init", "--steps", "2", "--device", "cpu"]
    )
    with np.load(tmp_path / "out/depth.npz") as b, np.load(dest / "depth.npz") as d:
        np.testing.assert_array_equal(b["depth"], d["depth_init"])
        assert np.abs(d["theta"][:, 1]).min() > 0.03
        assert d["log_grid"].shape == (4, 32, 32)
        assert (d["scales"] > 1.9).all()
        shift = F.interpolate(
            torch.from_numpy(d["log_grid"]).double()[:, None],
            size=(24, 32),
            mode="bilinear",
            align_corners=False,
        )[:, 0].numpy()
        np.testing.assert_allclose(d["depth"], b["depth"] * np.exp(shift), rtol=1e-7)
    run = json.loads((dest / "depth.json").read_text())
    assert run["optimizer"]["pair_samples"] > 0
    assert run["four_param_init"] and run["holdout_mod"] == 5

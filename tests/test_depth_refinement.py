"""Affine regression and standalone publication on frozen binary inputs."""

import json

import numpy as np
import pytest

from test_refine_inputs import _scene
from utils.global_v2.depth_refinement import affine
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
        ["--method", "joint", "--regularize"],
        ["--neighbors", "2"],
        ["--method", "grid", "--steps", "0"],
    ],
)
def test_reject_unused_switches(flags):
    with pytest.raises(SystemExit):
        parse_args(["--scene", "a", "--sparse_model", "b", "--output", "c", *flags])

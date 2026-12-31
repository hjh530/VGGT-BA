"""Grid depth calibration, differentiable warping, and input failures."""

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from utils.global_v2.depth_refinement import grid


def _data():
    h, w = 72, 88
    y, x = np.mgrid[:h, :w]
    z = 2 + 0.001 * x + 0.002 * y
    raw = np.stack([z / 2, z + 0.01])
    return dict(
        raw=raw,
        valid=np.ones_like(raw, dtype=bool),
        conf=np.ones_like(raw),
        scales=np.array([2.0, 1.0]),
        anchors=np.array(
            [[0, 10.7, 22.1, 2.02, 1.0, 10], [1, 36.8, 33.4, 2.23, 0.6, 20]]
        ),
        K=np.tile([[75.0, 0, 43.5], [0, 76.0, 35.5], [0, 0, 1]], (2, 1, 1)),
        R=np.tile(np.eye(3), (2, 1, 1)),
        C=np.array([[0.0, 0, 0], [0.06, 0, 0.005]]),
        edges=np.array([[0, 1]]),
    )


def _at(z, uv, hw):
    h, w = hw
    coords = 2 * (uv + 0.5) / uv.new_tensor([w, h]) - 1
    return F.grid_sample(
        z[None, None], coords[None, :, None], padding_mode="border", align_corners=False
    )[0, 0, :, 0]


def test_dynamic_warp_and_anchor_gradient_match_grid_sample():
    data = _data()
    p = grid._Problem(data, 16, True, "cpu", torch.float64)
    rng = torch.Generator().manual_seed(123)
    field = (
        torch.randn((2, 16, 16), dtype=torch.float64, generator=rng) * 0.002
    ).requires_grad_()
    mv, escape, _ = p.pair(field)
    actual = mv + 0.3 * escape + 0.25 * p.local(field)[0]

    # Reference directly resizes maps and projects source samples through world XYZ.
    hw = p.hw
    h, w = hw
    raw = torch.from_numpy(data["raw"] * data["scales"][:, None, None])
    d = (
        raw
        * F.interpolate(field[:, None], size=hw, mode="bilinear", align_corners=False)[
            :, 0
        ].exp()
    )
    K, R, C = [torch.from_numpy(data[k]) for k in ("K", "R", "C")]
    y, x = torch.meshgrid(
        *[(torch.arange(64, dtype=torch.float64) + 0.5) * k / 64 - 0.5 for k in hw],
        indexing="ij",
    )
    uv = torch.stack((x.flatten(), y.flatten()), 1)[p.source]
    hom = torch.cat((uv, torch.ones_like(uv[:, :1])), 1)
    xyz = (hom @ torch.linalg.inv(K[0]).T) * _at(d[0], uv, hw)[:, None]
    dest = (xyz @ R[0] + C[0] - C[1]) @ R[1].T
    z = dest[:, 2]
    target = (dest @ K[1].T)[:, :2] / z[:, None]
    radius = (2 * (target + 0.5) / target.new_tensor([w, h]) - 1).abs().amax(1)
    keep = (target >= 0).all(1) & (target <= target.new_tensor([w - 1, h - 1])).all(1)
    res = z.log() - _at(d[1], target, hw).log()
    terms = F.smooth_l1_loss(res, torch.zeros_like(res), reduction="none", beta=0.03)
    expected = (keep * terms + 0.3 * F.relu(radius - 0.99)).mean()
    anchors = torch.from_numpy(data["anchors"])
    for i, anchor in enumerate(anchors):
        xy = anchor[None, 1:3]
        log_z = _at(raw[i], xy, hw).log() + _at(field[i], xy, hw)
        expected = expected + 0.25 * anchor[4] / anchors[:, 4].sum() * F.smooth_l1_loss(
            log_z, anchor[3:4].log(), beta=0.05
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
    grad = torch.autograd.grad(actual, field)[0]
    torch.testing.assert_close(
        grad, torch.autograd.grad(expected, field)[0], rtol=0, atol=1e-12
    )
    assert torch.all(grad.abs().sum((1, 2)) > 0)


@pytest.mark.parametrize("size,joint", [(1, True), (16, False), (32, True)])
def test_refine_frozen_data(size, joint):
    data = _data()
    if not joint:
        del data["edges"]
    original = {k: v.copy() for k, v in data.items()}
    field, stats = grid.refine(data, size, joint, 3, "cpu")
    assert field.dtype == np.float32 and field.shape == (2, size, size)
    assert 0 < abs(field).max() <= 0.5
    assert [row["step"] for row in stats["trace"]] == [0, 3]
    assert bool(stats["pair_samples"]) == joint
    json.dumps(stats, allow_nan=False)
    for key, x in original.items():
        np.testing.assert_array_equal(data[key], x)


def test_bad_evidence_rejected():
    data = _data()
    data["C"][1, 0] = 1000
    with pytest.raises(ValueError, match="multi-view"):
        grid.refine(data, 16, True, 1, "cpu")
    data["anchors"][:, 4] = 0
    with pytest.raises(ValueError, match="weights"):
        grid.refine(data, 16, False, 1, "cpu")
    data["raw"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid depth"):
        grid.refine(data, 16, False, 1, "cpu")

"""Four-parameter calibration on a frozen camera-Z grid."""

from types import SimpleNamespace

import numpy as np
import pytest

from utils.global_v2.depth_refinement import four_param


def _surface():
    y, x = np.indices((48, 64))
    base = 1.7 * (1.4 + 0.4 * np.cos(x / 8) + 0.15 * np.sin(y / 5))
    K = np.array([[60.0, 0, 31.5], [0, 60.0, 23.5], [0, 0, 1]])
    valid = np.ones_like(base, bool)
    theta = np.array([0.03, 0.055, -0.03, 0.027])
    g = (
        1
        + theta[0]
        + base
        / np.median(base)
        * (theta[1] * (x - 31.5) / 60 + theta[2] * (y - 23.5) / 60 + theta[3])
    )
    expected = base / g
    obs = np.column_stack(
        [
            np.zeros(base.size),
            x.ravel(),
            y.ravel(),
            expected.ravel(),
            np.ones(base.size),
            np.arange(base.size),
        ]
    )[::7]
    return base, valid, K, obs, expected, theta


def test_recovers_ray_correction_in_calibrated_units():
    base, valid, K, obs, expected, theta = _surface()
    for factor in (1.0, 1000.0):
        train = obs.copy()
        train[:, 3] *= factor
        corrected, info = four_param.solve(base * factor, valid, K, train)
        assert info["status"] == "four_param" and info["rank"] == 4
        np.testing.assert_allclose(info["theta"], theta, rtol=0, atol=1e-5)
        np.testing.assert_allclose(
            info["q"], theta[1:] / np.median(base * factor), rtol=1e-4
        )
        np.testing.assert_allclose(corrected / factor, expected, rtol=1e-5)


def test_sparse_and_planar_inputs_preserve_scale():
    base, valid, K, obs, _, _ = _surface()
    for z, train, rank in [
        (base, obs[:0], 0),
        (base, obs[:15], 4),
        (np.full_like(base, 2.0), obs, 3),
    ]:
        corrected, info = four_param.solve(z, valid, K, train)
        assert info["status"] == "scale_support" and info["rank"] == rank
        np.testing.assert_array_equal(corrected, z)
        assert info["theta"] == [0.0] * 4 and not info["attempts"]


def test_all_pixels_bounded_far_from_anchors():
    base, valid, K, obs, _, _ = _surface()
    # Only the left part of the image is constrained by measured depths.
    obs = obs[obs[:, 1] < 24].copy()
    x, y = obs[:, 1:3].astype(int).T
    obs[:, 3] = base[y, x] / (1 + base[y, x] / np.median(base) * (x - 10) / 40)
    original = base.copy()
    result, info = four_param.solve(base, valid, K, obs)
    assert info["status"] == "four_param"
    np.testing.assert_array_equal(base, original)
    assert (base / result).min() >= 1 / np.sqrt(2) - 1e-8
    assert (base / result).max() <= np.sqrt(2) + 1e-8
    assert info["near_bound"] > 0


def test_observations_use_measured_pixels_and_strict_support():
    # Distinct frame index, output row and image ID. First point has 1 px
    # reprojection error. Its measured location maps to grid (1, 1).
    scene = SimpleNamespace(
        Ad=np.stack([np.eye(3), np.diag([0.5, 0.5, 1.0])]),
        sizes=np.array([[1, 1], [20, 20]]),
    )
    xy = np.array(
        [
            [3.0, 3.0],
            [3.01, 3.0],
            [19.0, 19.0],
            [1.0, 15.0],
            [9.0, 9.0],
            [15.0, 1.0],
            [0.0, 0.0],
        ]
    )
    ids = np.array([15, 21, 55, 14, 32, 45, 73])
    image = SimpleNamespace(id=78, point3D_ids=ids, xys=xy)
    f = dict(
        image=image, index=1, R=np.eye(3), K=np.eye(3), C=np.array([2.0, 0.0, 0.0])
    )
    pts = {
        pid: SimpleNamespace(xyz=f["C"] + 2 * np.r_[p, 1.0]) for pid, p in zip(ids, xy)
    }
    pts[15].xyz[0] += 2
    pts[14].xyz[1] += 4.1  # error > 2 pixels
    pts[45].xyz[2] = -1.0
    raw = np.ones((10, 10))
    valid = np.ones_like(raw, bool)
    valid[1, 2] = False  # zero weight at the first observation, positive at the next
    raw[5, 5] = 1.2  # edge in the 3x3 neighborhood of (4, 4)
    selected = four_param.observations(3, f, scene, pts, raw, valid)
    np.testing.assert_allclose(
        selected, [[3, 1, 1, 2, np.exp(-0.5), 15], [3, 9, 9, 2, 1, 55]]
    )
    scene.feature_masks = [None, np.ones((20, 20), dtype=bool)]
    scene.feature_masks[1][3, 3] = False
    masked = four_param.observations(3, f, scene, pts, raw, valid)
    np.testing.assert_array_equal(masked, selected[1:])
    with pytest.raises(ValueError, match="valid depth support"):
        selected[0, 1] += 1e-6
        four_param.solve(raw, valid, np.eye(3), selected)

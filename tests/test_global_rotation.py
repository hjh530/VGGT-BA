"""Synthetic rotation graph counterexamples, no image models or GT required."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from utils.global_v2 import rotation as ra


def _scene(n=3, count=180):
    settings = SimpleNamespace(
        body=np.arange(n),
        Rcb=np.tile(np.eye(3), (n, 1, 1)),
        K=np.array(
            [[[560.0 + 80 * i, 0.0, 310.0], [0.0, 520.0, 225.0], [0.0, 0.0, 1.0]] for i in range(n)]
        ),
        kp=[],
    )
    settings.camera_poses = lambda R, C: (R, C)

    def rays(i, uv):
        b = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(settings.K[i]).T
        return b / np.linalg.norm(b, axis=1, keepdims=True)

    settings.rays = rays
    R = Rotation.from_rotvec([[0.03 * i, -0.08 * i, 0.02 * i] for i in range(n)]).as_matrix()
    C = np.array([[i * 0.65, 0.02 * i**2, 0.1 * i] for i in range(n)])
    X = np.random.default_rng(22).uniform([-1, -1, 4], [2, 1, 8], (count, 3))
    for i in range(n):
        xyz = (X - C[i]) @ R[i].T @ settings.K[i].T
        settings.kp.append(xyz[:, :2] / xyz[:, 2:])
    raw = np.c_[np.arange(count), np.arange(count), np.linspace(0.85, 0.4, count)]
    return settings, R, C, raw


def test_direction_fallback_cache_and_rotation_correction():
    scene, true, centers, raw = _scene()
    prior = true.copy()
    prior[1] = Rotation.from_euler("x", 4.0, degrees=True).as_matrix() @ true[1]
    # Reverse pair order and use different IDs on the second view.
    scene.kp[1] = scene.kp[1][::-1].copy()
    idx = raw[:, 0][::-1]
    matches = {
        (1, 0): np.c_[idx, raw[:, [0, 2]]],
        (1, 2): np.c_[idx, raw[:, [1, 2]]],
        (0, 2): np.empty((0, 3)),
    }
    edges, measurements, stats = ra.verify(scene, prior, centers, matches)
    assert stats["visual"] == 2 and stats["fallback"] == 1
    assert stats["zero_match"] == 1
    assert set(edges) == {(0, 1), (1, 2)}
    np.testing.assert_allclose(edges[0, 1], matches[1, 0][:, [1, 0, 2]])
    loaded = json.loads(json.dumps(measurements, allow_nan=False))
    restored = ra.verified_edges(matches, loaded)
    for pair in edges:
        np.testing.assert_array_equal(edges[pair], restored[pair])
    for m in loaded:
        i, j = m["i"], m["j"]
        if m["source"] == "visual":
            np.testing.assert_allclose(m["R_ji"], true[j] @ true[i].T, atol=2e-6)
            t = true[j] @ (centers[i] - centers[j])
            np.testing.assert_allclose(m["t_ji"], t / np.linalg.norm(t), atol=2e-6)
            assert m["positive_fraction"] == 1.0
            assert m["angular_inliers"] == len(raw)
        else:
            assert m["R_ji"] is None and m["t_ji"] is None and m["weight"] == 15.0
            assert m["verified"] == 0
    result, actual, info = ra.average(scene, prior, centers, loaded)
    json.dumps(info, allow_nan=False)
    assert max(info["change_deg"]) > 2.0
    assert info["visual_components_after"] == 1
    assert info["details"][0]["alignment"] == "quaternion_mean"
    np.testing.assert_array_equal(centers, actual)
    np.testing.assert_allclose(result[1] @ result[0].T, true[1] @ true[0].T, atol=2e-6)


def test_rejected_measurement_keeps_ransac_mask_without_feature_edges():
    scene, R, C, raw = _scene(count=12)
    edges, rows, _ = ra.verify(scene, R, C, {(0, 1): raw})
    assert not edges
    assert rows[0]["source"] == "fallback"
    assert rows[0]["verified"] == len(raw)
    assert "angular_support" in rows[0]["rejection"]
    assert ra._unpack(rows[0]).all()


def test_angle_support_distinct_from_median_and_planarity():
    # Focal-plane points at a constant Z give a rank-two inlier cloud.
    grid = np.linspace(-0.2, 0.2, 32)
    xyz = np.c_[grid, np.sin(grid * 10.0), np.full_like(grid, 4.0)]
    t = np.array([-1.0, 0.0, 0.0])
    bi = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    bj = (xyz + t) / np.linalg.norm(xyz + t, axis=1, keepdims=True)
    prior = Rotation.from_euler("z", 12.0, degrees=True).as_matrix()
    quality = ra._quality(bi, bj, np.eye(3), t, prior, lambda: len(bi))
    assert not quality["rejection"] and quality["planar"] and quality["conflict"]
    base = len(bi) * np.clip(quality["median_parallax_deg"] / 15.0, 0.2, 1.0)
    assert quality["visual_weight"] == pytest.approx(base * 0.5 * 0.3)
    # Shift only the remaining correspondences to 3 degrees from their planes.
    normal = np.cross(t, bi)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    theta = np.deg2rad(3.0)
    bj[15:] = bj[15:] * np.cos(theta) + normal[15:] * np.sin(theta)
    quality = ra._quality(bi, bj, np.eye(3), t, prior, lambda: 13)
    assert quality["angular_inliers"] == 15
    assert quality["median_epipolar_deg"] == pytest.approx(3.0)
    assert not quality["rejection"]


def test_zero_normals_and_backwards_rays_are_not_structure():
    t = np.array([0.0, 0.0, 1.0])
    b = np.tile(t, (30, 1))
    quality = ra._quality(b, b, np.eye(3), t, np.eye(3), lambda: None)
    assert quality["angular_valid"] == quality["triangulated"] == 0
    assert quality["median_epipolar_deg"] is None and quality["singular_ratio"] is None
    assert "triangulation" in quality["rejection"]
    scene, R, C, _ = _scene()
    bi, bj = [scene.rays(i, scene.kp[i]) for i in (0, 1)]
    wrong_t = R[1] @ (C[1] - C[0])
    quality = ra._quality(bi, bj, R[1] @ R[0].T, wrong_t, np.eye(3), lambda: None)
    assert quality["positive_fraction"] == 0.0 and "cheirality" in quality["rejection"]


def test_lie_jacobian_central_differences_and_block_irls():
    i, j = np.array([0]), np.array([1])
    R = Rotation.from_rotvec([[0.4, -0.1, 0.6], [-0.2, 0.1, 1.0]]).as_matrix()
    for M in (Rotation.from_rotvec([[0.3, 0.12, -0.08]]).as_matrix(), R[j] @ R[i].transpose(0, 2, 1)):
        error = ra._residual(R, i, j, M)
        block = ra._jacobian_blocks(R[i], error)[0]
        eps = 1.0e-6
        for k in range(2):
            for axis in range(3):
                delta = np.zeros((2, 3))
                delta[k, axis] = eps
                high = ra._residual(R @ Rotation.from_rotvec(delta).as_matrix(), i, j, M)
                low = ra._residual(R @ Rotation.from_rotvec(-delta).as_matrix(), i, j, M)
                np.testing.assert_allclose(
                    (high - low)[0] / (2 * eps), (2 * k - 1) * block[:, axis], atol=1.0e-8
                )
    sigma = np.deg2rad(5.0)
    actual = ra._irls_weights(np.array([0.1**2 + 0.2**2]), np.array([3.0]))
    assert actual[0] == pytest.approx(3.0 * sigma**2 / (0.05 + sigma**2) ** 2)


def test_maximum_tree_reverse_and_parallel_edges():
    A, B = Rotation.from_rotvec([[0.2, -0.4, 0.0], [0.3, 0.2, 0.1]]).as_matrix()
    R = np.tile(np.eye(3), (3, 1, 1))
    out, tree = ra._maximum_tree(
        R,
        np.array([1, 0, 1]),
        np.array([0, 1, 2]),
        np.array([A, np.eye(3), B]),
        np.array([8.0, 2.0, 3.0]),
    )
    assert tree == [0, 2]
    np.testing.assert_allclose(out[1], A.T, atol=1.0e-12)
    np.testing.assert_allclose(out[2], B @ A.T, atol=1.0e-12)


def _edge(i, j, R, w=1.0):
    return dict(i=i, j=j, source="visual", R_ra=R.tolist(), weight=w)


def test_bad_visual_cycle_is_flagged_and_pure_fallback_is_not_support():
    scene, R, C, raw = _scene(n=5)
    pairs = {(i, i + 1): np.empty((0, 3)) for i in range(4)}
    _, rows, _ = ra.verify(scene, R, C, pairs)
    with pytest.raises(ValueError, match="fallback only"):
        ra.average(scene, R, C, rows)
    rows = [_edge(i, j, R[j] @ R[i].T) for i in range(5) for j in range(i + 1, 5)]
    bad = Rotation.from_euler("y", 35.0, degrees=True).as_matrix() @ R[-1] @ R[0].T
    rows[3] = _edge(0, 4, bad, w=1.2)
    out, _, info = ra.average(scene, R, C, rows)
    assert info["rejected_pairs"] == [[0, 4]]
    assert info["components_after"] == 1
    assert max(info["change_deg"]) < 0.1
    report = info["details"][0]
    for step in ("l1", "irls"):
        assert report[step]["final"] < report[step]["initial"]
    assert np.isfinite(out).all()


def test_rig_lift_and_skip_same_body():
    scene, R, C, _ = _scene(n=2)
    scene.body = np.array([0, 0, 1])
    scene.Rcb = Rotation.from_rotvec([[0.1, 0.0, 0.2], [0.1, -0.2, 0.5], [-0.1, 0.1, 0.2]]).as_matrix()
    lever = np.array([0.2, -0.1, 0.3])
    cam = scene.Rcb @ R[scene.body]
    rows = [_edge(0, 1, np.eye(3), 800.0), _edge(1, 2, cam[2] @ cam[1].T)]
    pred = R.copy()
    pred[1] = Rotation.from_euler("y", 3.0, degrees=True).as_matrix() @ R[1]
    result, actual, info = ra.average(scene, pred, C, rows)
    np.testing.assert_array_equal(actual, C)
    assert info["same_body_skipped"] == 1
    np.testing.assert_allclose(result[1] @ result[0].T, R[1] @ R[0].T, atol=1e-12)
    assert np.linalg.norm((pred[1] - result[1]).T @ lever) > 0.001

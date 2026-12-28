"""Independent numerical checks of the global_v2 sparse block solver."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from utils.global_v2.scene import Scene
from utils.global_v2.solver import _loss, _project, bata, solve


def _scene(rig=False):
    """Non-coplanar synthetic landmarks, distinct intrinsics and a world offset."""
    rng = np.random.default_rng(123)
    world = np.array([1.0, 2.0, -3.0])
    centers = world + [[0.0, 0.0, 0.0], [1.5, -0.1, 0.12], [-0.3, 0.85, 0.17], [0.25, 0.47, 0.25]]
    points = world + rng.uniform([-1.0, -1.0, 3.5], [1.0, 1.0, 7.0], (50, 3))
    R = Rotation.from_rotvec(rng.normal(size=(4, 3)) * 0.04).as_matrix()
    scene = Scene.__new__(Scene)
    scene.body = np.repeat(np.arange(4), 2 if rig else 1)
    n = len(scene.body)
    scene.Rcb = np.tile(np.eye(3), (n, 1, 1))
    scene.tcb = np.zeros((n, 3))
    scene.metric = rig
    if rig:
        scene.Rcb[1::2] = Rotation.from_euler("y", 9, degrees=True).as_matrix()
        scene.tcb[1::2] = -scene.Rcb[1::2] @ np.array([0.21, -0.05, 0.04])
    scene.K = np.tile(np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]]), (n, 1, 1))
    scene.K[0, 1, 1] = 510.0
    scene.radial = np.linspace(0, 0.02, n)
    Rcw, C = scene.camera_poses(R, centers)
    scene.kp = [scene.project(i, (points - C[i]) @ Rcw[i].T) for i in range(n)]
    tracks = [[(i, j) for i in range(n)] for j in range(len(points))]
    return scene, R, centers, points, tracks


def _perturb(R, C, X, rotate=False, metric=False):
    rng = np.random.default_rng(567)
    R0 = R.copy()
    if rotate:
        R0[1:] = Rotation.from_rotvec(rng.normal(size=(len(R) - 1, 3)) * 0.02).as_matrix() @ R0[1:]
    C0 = C + rng.normal(size=C.shape) * 0.06
    C0[0] = C[0]
    if not metric:
        C0[1, 0] = C[1, 0]
    return R0, C0, X + rng.normal(size=X.shape) * 0.09


def _diff(fun, x, eps=1e-6):
    return np.column_stack([(fun(x + d) - fun(x - d)) / (2 * eps) for d in eps * np.eye(len(x))])


def test_bata_value():
    scale, residual, _ = bata([0, 0, 1], [3, 0, 4])
    assert scale == pytest.approx(0.16)
    np.testing.assert_allclose(residual, [-0.48, 0.0, 0.36])
    assert np.linalg.norm(residual) == pytest.approx(0.6)
    scale, residual, J = bata([0, 0, 1], [0, 0, 0])
    assert scale == 1e-5
    np.testing.assert_array_equal(residual, [0, 0, 1])
    np.testing.assert_array_equal(J, -1e-5 * np.eye(3))


@pytest.mark.parametrize("v", [[3.0, 0.0, 4.0], [0.3, 0.2, -1.0], [50.0, 1.0, 0.001]])
def test_bata_jacobian(v):
    v = np.array(v)
    d = np.array([0.0, 0.0, 1.0])
    alpha, _, J = bata(d, v)
    if v[2] < 0.01:
        assert alpha == 1e-5
    np.testing.assert_allclose(J, _diff(lambda x: bata(d, x)[1], v), atol=2e-10)
    np.testing.assert_allclose(-J, _diff(lambda c: bata(d, v - c)[1], np.zeros(3)), atol=2e-10)


def test_robust_block_not_per_coordinate():
    cost, weights = _loss(np.array([[0.06, 0.08, 0.1], [0.03, 0.0, 0.0]]), "huber", 0.1)
    np.testing.assert_allclose(weights, [1 / np.sqrt(2), 1])
    assert cost == pytest.approx(0.5 * (0.02 * np.sqrt(2) - 0.01 + 0.0009))
    cost, weights = _loss(np.array([[6.0, 8.0]]), "cauchy", 8)
    np.testing.assert_allclose(weights, [64 / 164])
    assert cost == pytest.approx(32 * np.log1p(100 / 64))


def test_pixel_jacobian_including_rotated_lever_and_radial():
    scene, R, C, X, _ = _scene(True)
    i, b = 3, 1
    y = R[b] @ (X[0] - C[b])
    uv, Jp, Jc = _project(
        y[None], R[[b]], scene.Rcb[[i]], scene.tcb[[i]], scene.K[[i]], scene.radial[[i]], rotate=True
    )
    np.testing.assert_allclose(uv[0], scene.kp[i][0])

    def evaluate(delta):
        rot = Rotation.from_rotvec(delta[3:6]).as_matrix() @ R[b]
        arm = -scene.Rcb[i].T @ scene.tcb[i]
        center = C[b] + delta[:3] + rot.T @ arm
        return scene.project(i, scene.Rcb[i] @ rot @ (X[0] + delta[6:] - center))

    np.testing.assert_allclose(np.c_[Jc[0], Jp[0]], _diff(evaluate, np.zeros(9)), atol=1e-7)


@pytest.mark.parametrize("stage", ["gp", "fixed", "full", "refine"])
@pytest.mark.parametrize("rig", [False, True])
def test_recovery_and_exact_gauge(stage, rig):
    scene, R, C, X, tracks = _scene(rig)
    R0, C0, X0 = _perturb(R, C, X, stage in ("full", "refine"), rig)
    before = [a.copy() for a in (R0, C0, X0, scene.K, scene.radial, scene.Rcb, scene.tcb)]
    r, c, x, report = solve(scene, R0, C0, X0, tracks, stage)
    json.dumps(report, allow_nan=False)
    for original, current in zip(before, (R0, C0, X0, scene.K, scene.radial, scene.Rcb, scene.tcb)):
        np.testing.assert_array_equal(original, current)
    assert report["initial_cost"] > report["final_cost"]
    assert report["converged"]
    assert np.all(np.diff(report["accepted_costs"]) < 0)
    assert report["gauge"]["scale_observable"] == rig
    assert report["gauge"]["scale_body"] == (None if rig else 1)
    assert report["gauge"]["scale_axis"] == (None if rig else 0)
    if not rig:
        assert c[1, 0] == C0[1, 0]
    np.testing.assert_array_equal(c[0], C0[0])
    np.testing.assert_array_equal(r[0], R0[0])
    if stage in ("fixed", "gp"):
        np.testing.assert_array_equal(r, R0)
    np.testing.assert_allclose(c, C, atol=1e-7)
    np.testing.assert_allclose(x, X, atol=1e-7)
    np.testing.assert_allclose(r, R, atol=1e-7)


def test_reject_zero_baseline_pure_rotation_disconnected_and_inconsistent_tracks():
    scene, R, C, X, tracks = _scene()
    with pytest.raises(ValueError, match="baseline"):
        solve(scene, R, np.zeros_like(C), X, tracks, "gp")
    disjoint = [t[:2] if j < 25 else t[2:] for j, t in enumerate(tracks)]
    with pytest.raises(ValueError, match="components=2"):
        solve(scene, R, C, X, disjoint, "gp")
    with pytest.raises(ValueError, match="unsupported_bodies"):
        solve(scene, R, C, X, [t[:3] for t in tracks], "gp")
    with pytest.raises(ValueError, match="multiple tracks"):
        solve(scene, R, C, X, tracks[:-1] + [tracks[0]], "full")
    scene.kp = [scene.project(i, X @ R[i].T) for i in range(len(R))]
    with pytest.raises(ValueError, match="pure rotation"):
        solve(scene, R, np.zeros_like(C), X, tracks, "gp")


def test_underconstrained_full_ba_and_memory_guard():
    scene, R, C, X, tracks = _scene()
    with pytest.raises(ValueError, match="Schur"):
        solve(scene, R, C, X[:3], tracks[:3], "full")
    with pytest.raises(MemoryError):
        solve(scene, R, C, X, tracks, "gp", memory_mb=0.001)


def test_weak_variables_are_frozen_by_body():
    scene, R, C, X, tracks = _scene()
    weak = [t if j == 0 else t[:-1] for j, t in enumerate(tracks)]
    r, c, _, stats = solve(scene, R, C, X, weak, "full")
    assert 3 in stats["fixed_bodies"]
    np.testing.assert_array_equal(r[3], R[3])
    np.testing.assert_array_equal(c[3], C[3])
    scene, R, C, X, tracks = _scene(True)
    weak_face = [t if j == 0 else t[:-1] for j, t in enumerate(tracks)]
    _, _, _, stats = solve(scene, R, C, X, weak_face, "full")
    assert 3 in stats["optimized_bodies"]
    assert stats["support_by_body"][3] == len(tracks) + 1


@pytest.mark.parametrize("last_support", [50, 2])
def test_alternating_sensors_do_not_measure_scale(last_support):
    scene, R, C, X, _ = _scene(True)
    views = [0, 3, 4, 7]
    for key in ("Rcb", "tcb", "K", "radial"):
        setattr(scene, key, getattr(scene, key)[views])
    scene.kp = [scene.kp[i] for i in views]
    scene.body = np.arange(4)
    tracks = [[(i, j) for i in range(4 if j < last_support else 3)] for j in range(50)]

    # Arbitrary rescaling about the first optical center leaves all measurements
    # identical even though the calibrated lever is different at each time.
    _, optical = scene.camera_poses(R, C)
    lever = optical - C
    scaled_C = optical[0] + 2.7 * (optical - optical[0]) - lever
    scaled_X = optical[0] + 2.7 * (X - optical[0])
    rot, centers = scene.camera_poses(R, scaled_C)
    for i in range(len(views)):
        uv = scene.project(i, (scaled_X - centers[i]) @ rot[i].T)
        np.testing.assert_allclose(uv, scene.kp[i], rtol=0, atol=1e-12)
    _, _, _, report = solve(scene, R, C, X, tracks, "full")
    gauge = report["gauge"]
    assert not gauge["scale_observable"]
    assert (3 in report["fixed_bodies"]) == (last_support == 2)
    # Freezing the weak pose can anchor scale numerically. Avoid a second lock.
    assert (gauge["scale_body"] is None) == (last_support == 2)


@pytest.mark.parametrize("stereo", [False, True])
def test_scale_requires_synchronized_baseline_on_supported_structure(stereo):
    scene, R, C, X, _ = _scene(True)
    # The last body has only two observations of one point, one per sensor.
    # Remove its residuals too when checking scale on the supported cameras.
    selected = range(6) if stereo else [0, 2, 4]
    tracks = [[(i, j) for i in selected] for j in range(50)]
    tracks[0].extend([(6, 0), (7, 0)])
    _, _, _, report = solve(scene, R, C, X, tracks, "full")
    gauge = report["gauge"]
    assert gauge["scale_observable"] is stereo
    assert gauge["weak_bodies"] == [3]
    assert gauge["scale_body"] is None
    evidence = gauge["scale_evidence"]
    assert evidence["excluded_bodies"] == [3]
    assert evidence["observations"] == len(selected) * 50
    assert evidence["synchronous_bodies"] == ([0, 1, 2] if stereo else [])
    assert evidence["reason"]
    if stereo:
        assert evidence["rank_test"] == "passed" and evidence["scale_direction_ratio"] > 1e-12


def test_stereo_point_unconnected_to_other_times_cannot_set_map_scale():
    scene, R, C, X, _ = _scene(True)
    # A point observed only by the first stereo pair has metric depth but no
    # link to the moving cameras. The rest is an ordinary monocular map.
    tracks = [[(0, 0), (1, 0)]] + [[(i, j) for i in (0, 2, 4, 6)] for j in range(1, 50)]
    _, _, _, report = solve(scene, R, C, X, tracks, "full")
    assert not report["gauge"]["scale_observable"]
    assert report["gauge"]["scale_body"] is not None


def test_stereo_identical_optical_centers_and_distinct_rotations():
    scene, R, C, X, tracks = _scene(True)
    scene.tcb[:] = 0
    rotations, centers = scene.camera_poses(R, C)
    scene.kp = [scene.project(i, (X - c) @ r.T) for i, (r, c) in enumerate(zip(rotations, centers))]
    _, _, _, report = solve(scene, R, C, X, tracks, "full")
    assert not report["gauge"]["scale_observable"]
    assert report["gauge"]["scale_evidence"]["synchronous_bodies"] == []
    assert report["gauge"]["scale_body"] == 1

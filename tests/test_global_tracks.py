"""Counterexamples for cycle support, camera-Z fusion, filtering and completion."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from utils.global_v2.scene import project, undistort
from utils.global_v2.tracks import (
    _bucket_mask,
    build_tracks,
    close_new,
    complete,
    complete_merge,
    depth_initialization,
    depth_weights,
    filter_points,
    initialize,
    pixel_limit,
    prefilter,
    projection_jacobian,
)


def make_scene(n=7, xyz=(0.1, 0.08, 4.0), radial=0.0, tilted=False):
    X = np.asarray(xyz, float).reshape(-1, 3)
    centers = np.column_stack([np.linspace(-0.5, 0.5, n), 0.1 * (np.arange(n) % 2), np.zeros(n)])
    R = Rotation.from_euler("y", np.linspace(-8, 8, n) * int(tilted), degrees=True).as_matrix()
    K = np.tile([[450.0, 0.0, 300.0], [0.0, 450.0, 256.0], [0.0, 0.0, 1.0]], (n, 1, 1))
    scene = SimpleNamespace(
        ids=17 + np.arange(n) * 3,
        sizes=np.tile([600, 512], (n, 1)),
        K=K,
        radial=np.full(n, radial),
        metric=False,
    )
    scene.camera_poses = lambda R, C: (R, C)
    scene.rays = lambda i, uv: undistort(K[i], scene.radial[i], uv)
    scene.project = lambda i, cam: project(K[i], scene.radial[i], cam)
    cam = np.asarray([(X - center) @ r.T for center, r in zip(centers, R)])
    scene.kp = [scene.project(i, x) for i, x in enumerate(cam)]
    scene.z = cam[:, 0, 2]
    scene.depth_samples = lambda i, uv: (np.full(len(uv), scene.z[i]), np.ones(len(uv)))
    return scene, R, centers, X


def edges(*pairs):
    return {ij: np.array([[0, 0, 0.5]]) for ij in pairs}


def tr(*views):
    return [(i, 0) for i in views]


TRIANGLE = [(0, 1), (1, 2), (2, 0)]
OTHER = [(3, 4), (4, 5), (5, 3)]


@pytest.mark.parametrize(
    "pairs,result,bridges",
    [
        ([], [], 0),
        ([(0, 1), (1, 2)], [], 2),
        ([(0, 1), (1, 2), (1, 0)], [], 2),
        (TRIANGLE + [(0, 0), (2, 3)], [tr(0, 1, 2)], 1),
        (TRIANGLE + OTHER + [(2, 3)], [tr(0, 1, 2), tr(3, 4, 5)], 1),
    ],
)
def test_only_nonbridge_components_keep_tracks(pairs, result, bridges):
    scene, R, C, _ = make_scene()
    tracks, stats = build_tracks(scene, R, C, edges(*pairs))
    assert tracks == result
    assert stats["bridges"] == bridges


def test_conflicting_ids_deduplicated_and_sorted_by_score():
    scene, R, C, _ = make_scene()
    scene.kp[0] = np.repeat(scene.kp[0], 2, axis=0)
    graph = edges(*TRIANGLE)
    graph[0, 1] = np.array([[0, 0, 0.1], [1, 0, 0.9], [1, 0, 0.8]])
    graph[2, 0] = np.array([[0, 1, 0.8]])
    graph[1, 0] = np.array([[0, 1, 0.84]])
    tracks, stats = build_tracks(scene, R, C, graph)
    assert tracks == [[(0, 1), (1, 0), (2, 0)]]
    assert stats["duplicate_edges"] == 2
    assert stats["view_conflicts"] == 1
    assert stats["redundant_edges"] == 1


@pytest.mark.parametrize("z", [-3.0, 3000.0])
def test_reject_behind_and_near_parallel(z):
    scene, R, C, _ = make_scene(xyz=(0.1, 0.1, z))
    tracks, _ = build_tracks(scene, R, C, edges(*TRIANGLE))
    assert not tracks


def test_mixed_points_split_induced_subgraphs_and_recheck_bridges():
    scene, R, C, _ = make_scene(6, xyz=(-1.0, 0.0, 4.0))
    other, _, _, _ = make_scene(6, xyz=(1.0, 0.0, 4.0))
    scene.kp[3:] = other.kp[3:]
    # Two wrong edges make the entire component bridgeless.
    links = TRIANGLE + OTHER + [(0, 3), (2, 5)]
    tracks, stats = build_tracks(scene, R, C, edges(*links))
    assert stats["split_attempts"] and sorted(tracks) == [tr(0, 1, 2), tr(3, 4, 5)]
    tracks, _ = build_tracks(scene, R, C, edges(*[p for p in links if p != (5, 3)]))
    assert tracks == [tr(0, 1, 2)]
    tracks, _ = build_tracks(scene, R, C, edges((0, 1), (1, 3), (3, 0)))
    assert tracks == []


def test_camera_z_fusion_with_tilt_and_confidence():
    scene, R, C, X = make_scene(4, radial=0.2, tilted=True)
    w = depth_weights([2.0, 4.0, np.nan, -1.0, 2.0], [0.8, 0.8, 0.8, 0.8, 0.4])
    np.testing.assert_allclose(w, [80, 20, 0.0, 0.0, 40.0])
    scene.z[0] = np.nan
    fitted, tracks, stats = initialize(scene, R, C, [tr(0, 1, 2, 3)])
    np.testing.assert_allclose(fitted, X, atol=1e-10)
    assert tracks == [tr(0, 1, 2, 3)] and stats["missing_depth"] == 1
    scene.z[1] = np.nan
    initial, tracks, _ = depth_initialization(scene, R, C, tracks)
    np.testing.assert_allclose(initial, X, atol=1e-10)
    assert prefilter(scene, R, C, initial, tracks)[0].shape == (0, 3)


def test_prefilter_recomputes_once_from_kept_depths():
    scene, R, C, X = make_scene(4)
    scene.kp[2][0, 0] += 80.0
    fitted, tracks, stats = initialize(scene, R, C, [tr(0, 1, 2, 3)])
    assert tracks == [tr(0, 1, 3)]
    assert stats["angle_over_5"] == 1 and stats["angle_after_deg"]["max"] < 1e-5
    np.testing.assert_allclose(fitted, X)


def test_p98_in_separate_buckets_and_metric_cap():
    sigma = np.array([0.1, 0.11, 0.12, 0.3, 0.8, 0.7, 11.0, 1.0])
    ranges = np.ones_like(sigma) * 10
    lengths = np.array([2, 2, 2, 4, 4, 4, 4, 20])
    metric, stats = _bucket_mask(sigma, ranges, lengths, True)
    assert metric.tolist() == [True, True, True, True, True, True, False, True]
    assert stats["buckets"]["2"]["p98_native"] == 0.12
    assert stats["buckets"]["3"]["p98_native"] is None
    assert stats["buckets"]["10+"]["samples"] == 1
    assert stats["buckets"]["4"]["samples"] == 3
    model, _ = _bucket_mask(sigma, ranges, lengths, False)
    assert model[4]
    np.testing.assert_array_equal(model, _bucket_mask(sigma * 15, ranges * 15, lengths, False)[0])


def test_gp_retains_two_views_and_projection_jacobian_matches_difference():
    scene, R, C, X = make_scene(3, radial=0.3, tilted=True)
    scene.kp[2][0, 0] += 120.0
    pts, tracks, _, stats = filter_points(scene, R, C, X, [tr(0, 1, 2)], "gp")
    assert tracks == [tr(0, 1)]
    assert stats["uncertainty"]["buckets"]["2"]["samples"] == 1
    assert not filter_points(scene, R, C, pts, tracks, "first")[1]
    cam = np.einsum("nij,nj->ni", R, X - C)
    actual = projection_jacobian(scene, R, np.arange(3), cam)
    for j in range(3):
        delta = np.eye(3)[j] * 1e-6
        for i in range(3):
            def f(x):
                return scene.project(i, R[i] @ (x - C[i]))

            expected = (f(X[0] + delta) - f(X[0] - delta)) / (2e-6)
            np.testing.assert_allclose(actual[i, :, j], expected, atol=1e-7)


def test_first_rejection_never_returns_and_only_new_cycles_survive():
    scene, R, C, X = make_scene()
    scene.kp[3][0, 0] += 8.0
    clean, core, banned, stats = filter_points(scene, R, C, X, [tr(0, 1, 2, 3)], "first")
    assert banned == {(3, 0)} and stats["changed"]
    scene.kp[3][0, 0] -= 8.0  # ban must still apply if reprojection later improves
    graph = edges(*TRIANGLE, (0, 3), (1, 3), (2, 4), (1, 5), (5, 6), (6, 2))
    for v in graph.values():
        v.flags.writeable = False
    xyz, grown, stats = complete_merge(scene, R, C, clean, core, graph, banned)
    assert len(grown[0]) == 6 and stats["added"] == 3 and stats["banned_edges"] == 2
    _, closed, stats = close_new(scene, R, C, xyz, grown, graph, banned, clean, core)
    assert sorted(closed[0]) == tr(0, 1, 2, 5, 6)
    assert stats["pruned"] == 1 and stats["new_on_cycles"] == 2
    assert core == [tr(0, 1, 2)] and (3, 0) not in grown[0]
    _, result, _ = complete(scene, R, C, clean, core, graph, banned)
    assert result == closed


def test_merge_requires_true_edge_and_unscaled_four_pixel_test():
    scene, R, C, X = make_scene(6)
    scene.sizes[:] = [2000, 1536]
    assert pixel_limit(scene, 0, 6) == 18.0 and pixel_limit(scene, 0, 3) == 9.0
    tracks = [tr(0, 1, 2), tr(3, 4, 5)]
    X = np.vstack((X, X + [0.01, 0.0, 0.0]))
    assert complete(scene, R, C, X, tracks, {}, set())[1] == tracks
    graph = edges(*(TRIANGLE + OTHER + [(2, 3)]))
    assert complete(scene, R, C, X, tracks, graph, set())[1] == tracks
    assert len(complete(scene, R, C, X, tracks, graph, set(), policy="legacy")[1]) == 1
    graph.update(edges((0, 4)))
    merged, joined, stats = complete(scene, R, C, X, tracks, graph, set())
    assert joined == [tr(0, 1, 2, 3, 4, 5)] and stats["merged"] == 1
    np.testing.assert_allclose(merged[0], X.mean(axis=0))
    scene.kp[0][0, 1] += 4.1
    assert complete(scene, R, C, X, tracks, graph, set())[1] == tracks


def test_final_uses_both_parallaxes_and_never_updates_poses():
    scene, R, C, X = make_scene(3)
    tracks = [tr(0, 1, 2)]
    initial = R.copy(), C.copy(), scene.K.copy()
    _, clean, _, stats = filter_points(scene, R, C, X, tracks, "final")
    assert clean == tracks and not stats["changed"]
    # Very small focal length permits almost parallel rays within 3 px.
    scene.K[:, 0, 0] = scene.K[:, 1, 1] = 10.0
    scene.kp = [np.array([[300.0, 256.0]]) for _ in range(3)]
    assert not filter_points(scene, R, C, X, tracks, "final")[1]
    assert not filter_points(scene, R, C * 0.0, X, tracks, "final")[1]
    np.testing.assert_array_equal(R, initial[0])
    np.testing.assert_array_equal(C, initial[1])


@pytest.mark.parametrize("two_cores", [False, True], ids=["complete", "merge"])
@pytest.mark.parametrize("reverse_copy", [False, True], ids=["single", "duplicate"])
def test_no_single_bridge_reentry(two_cores, reverse_copy):
    s, R, C, A = make_scene(6, xyz=(0.0, 0.0, 4.0))
    other, _, _, B = make_scene(6, xyz=(0.04, 0.0, 4.0))
    s.kp[3:] = other.kp[3:]
    links = TRIANGLE + OTHER + [(0, 4)]
    if reverse_copy:
        links.append((4, 0))
    graph = edges(*links)
    initial, stats = build_tracks(s, R, C, graph)
    assert stats["bridges"] == 1 and len(initial) == 2
    core = [tr(0, 1, 2), tr(3, 4, 5)] if two_cores else [tr(0, 1, 2)]
    xyz = np.vstack([A, B]) if two_cores else A.copy()
    expected = {frozenset(t): x.copy() for t, x in zip(core, xyz)}
    out_x, out_t, _ = complete(s, R, C, xyz, core, graph, set())
    assert len(out_x) == len(out_t) == len(expected)
    assert {frozenset(t) for t in out_t} == set(expected)
    for t, x in zip(out_t, out_x):
        np.testing.assert_array_equal(x, expected[frozenset(t)])


@pytest.mark.parametrize("two_cores", [False, True], ids=["complete", "merge"])
def test_accept_real_cross_cycle(two_cores):
    s, R, C, A = make_scene(6, xyz=(0.0, 0.0, 4.0))
    graph = edges(*(TRIANGLE + OTHER + [(0, 4), (2, 5)]))
    core = [tr(0, 1, 2), tr(3, 4, 5)] if two_cores else [tr(0, 1, 2)]
    xyz = np.repeat(A, len(core), axis=0)
    out_x, out_t, _ = complete(s, R, C, xyz, core, graph, set())
    assert len(out_t) == 1 and sorted(out_t[0]) == tr(0, 1, 2, 3, 4, 5)
    np.testing.assert_allclose(out_x, A, atol=1e-10)


def test_bucket_strictly_above_nearest_rank_and_scale_invariance():
    sigma = np.r_[np.linspace(0.01, 0.48, 48), 0.5, 0.5, 0.7, 100.0]
    ranges = np.full(len(sigma), 5.0)
    lengths = np.arange(10, 10 + len(sigma))
    keep, stats = _bucket_mask(sigma, ranges, lengths, False)
    assert keep[:-2].all() and not keep[-2:].any()
    assert stats["buckets"]["10+"]["order_index"] == 49
    assert stats["buckets"]["10+"]["p98_native"] == 0.5
    for scale in (0.003, 2.7, 1500):
        mask, _ = _bucket_mask(sigma * scale, ranges * scale, lengths, False)
        np.testing.assert_array_equal(mask, keep)


def test_refine_only_for_committed_changes():
    from utils.global_v2.pipeline import refine_reasons

    def row(stage, **stats):
        return dict(stage=stage, stats=stats)

    ordinary = [row("fixed", pose_changed=True), row("full", pose_changed=True)]
    assert not refine_reasons(ordinary)
    rolled_back = ordinary + [row("complete", changed=True), row("closure", net_changed=False)]
    assert not refine_reasons(rolled_back)
    assert refine_reasons(rolled_back + [row("first", changed=True)]) == ["first"]
    assert refine_reasons([row("closure", net_changed=True)]) == ["closure"]
    assert refine_reasons([row("relocation", changed=True)]) == ["relocation"]
    assert refine_reasons([row("full", pose_selection_changed=True)]) == ["full_pose_selection"]

"""Adversarial cases for committing changes to frozen first-pass tracks."""

import numpy as np
import pytest

from test_global_tracks import OTHER, TRIANGLE, edges, make_scene, tr
from utils.global_v2.tracks import complete, final_associations


@pytest.mark.parametrize("failure", ["bridge", "ray_disagreement"])
def test_late_rollback_keeps_weighted_merge_and_unrelated_point(failure):
    s, R, C, _ = make_scene(13)
    # A acquires observation 12 before merging with B. C would change their
    # weighted XYZ, while D has no connection to any of the three proposals.
    points = np.array([[0, 0, 4], [0.012, 0, 4], [0.04, 0, 4], [-0.3, 0.1, 5]])
    core = [tr(i, i + 1, i + 2) for i in range(0, 12, 3)]
    pairs = TRIANGLE + OTHER + [(6, 7), (7, 8), (8, 6), (9, 10), (10, 11), (11, 9)]
    pairs += [(0, 12), (1, 12), (0, 3), (1, 4), (3, 7)]
    if failure == "ray_disagreement":
        pairs.append((4, 8))
        # Even two cross links cannot rescue C. Views 0 and 6 share a
        # center and observe directions over 10 degrees apart, so no point
        # can be within 5 degrees of both. The 4 px merge gate still passes.
        s.K[:, 0, 0] = s.K[:, 1, 1] = 25
        C[6] = C[0]
        points[2] = [0, 0.8, 4]
    proposal = np.average(points[:3], axis=0, weights=[4, 3, 3])
    for i, p in enumerate([0] * 3 + [1] * 3 + [2] * 3 + [3] * 3 + [0]):
        s.kp[i] = s.project(i, points[[p]] - C[i])
        if p < 3:
            assert np.linalg.norm(s.project(i, proposal[None] - C[i]) - s.kp[i]) < 4
    for array in (R, C, s.K, s.radial, points):
        array.flags.writeable = False
    xyz, tracks, _ = complete(s, R, C, points, core, edges(*pairs), set())
    assert len(tracks) == 3 and sorted(tracks[0]) == tr(0, 1, 2, 3, 4, 5, 12)
    assert tracks[1:] == core[2:]
    np.testing.assert_allclose(xyz[0], (4 * points[0] + 3 * points[1]) / 7)
    np.testing.assert_array_equal(xyz[1:], points[2:])


def test_incomplete_core_is_preserved_even_if_one_endpoint_supports_another_cycle():
    s, R, C, X = make_scene(6)
    core = [tr(1, 2, 0)]
    graph = edges((0, 1), (1, 2), (0, 3), (0, 4), *OTHER)
    xyz, tracks, _ = complete(s, R, C, X, core, graph, set())
    assert tracks == [tr(1, 2, 0)]
    np.testing.assert_array_equal(xyz, X)


def test_invalid_duplicate_conflicting_and_banned_links_cannot_close_a_bridge():
    s, R, C, X = make_scene(8)
    s.kp[1] = np.repeat(s.kp[1], 2, axis=0)
    graph = edges(*TRIANGLE, *OTHER, (1, 3), (3, 1), (0, 6), (6, 4), (0, 7), (1, 7))
    graph[1, 3] = np.repeat(graph[1, 3], 3, axis=0)
    # The second feature in view 1 would provide a second path to 4 if it
    # could be added alongside the first feature of the same view.
    graph[0, 1] = np.array([[0, 0, 1], [0, 1, 1]])
    graph[1, 4] = np.array([[1, 0, 1]])
    graph[2, 4] = np.array([[0, -1, 1], [1, 0, 1], [0.5, 0, 1]])
    graph[2, 2] = graph[2, 8] = graph[-1, 3] = graph[0, 7]
    for rows in graph.values():
        rows.flags.writeable = False
    banned = {(6, 0)}
    xyz, tracks, _ = complete(s, R, C, X, [tr(0, 1, 2)], graph, banned)
    assert banned == {(6, 0)}
    assert tracks == [tr(0, 1, 2, 7)]
    np.testing.assert_array_equal(xyz, X)


def test_released_observation_is_retried_for_another_point():
    s, R, C, X = make_scene(6)
    s.kp[2] = np.repeat(s.kp[2], 2, axis=0)
    # Both tracks observe view 2, which precludes any merge. Feature 5
    # first attaches to A by a bridge. Only B can support it on a cycle.
    core = [tr(0, 1, 2), [(2, 1), (3, 0), (4, 0)]]
    graph = edges(*TRIANGLE, (3, 4), (0, 5), (3, 5), (4, 5))
    graph[2, 3] = graph[2, 4] = np.array([[1, 0, 1]])
    X = np.vstack([X, X + [0.01, 0, 0]])
    for order in (graph, dict(reversed(graph.items()))):
        xyz, tracks, _ = complete(s, R, C, X, core, order, set())
        assert tracks == [core[0], core[1] + [(5, 0)]]
        np.testing.assert_array_equal(xyz, X)


def test_released_view_can_use_a_different_feature_on_a_real_cycle():
    s, R, C, X = make_scene(4)
    s.kp[3] = np.repeat(s.kp[3], 2, axis=0)
    graph = edges(*TRIANGLE, (0, 3))
    graph[1, 3] = graph[2, 3] = np.array([[0, 1, 1]])
    xyz, tracks, _ = complete(s, R, C, X, [tr(0, 1, 2)], graph, set())
    assert tracks == [tr(0, 1, 2) + [(3, 1)]]
    np.testing.assert_array_equal(xyz, X)


@pytest.mark.parametrize("z", [-4.0, 3000.0, 1.0e9])
@pytest.mark.parametrize("two_cores", [False, True], ids=["complete", "merge"])
def test_negative_depth_small_parallax_or_singular_fit_rejects_cross_cycle(z, two_cores):
    s, R, C, X = make_scene(6, xyz=(0, 0, z))
    core = [tr(0, 1, 2), tr(3, 4, 5)] if two_cores else [tr(0, 1, 2)]
    graph = edges(*TRIANGLE, *OTHER, (0, 4), (2, 5))
    X = np.repeat(X, len(core), axis=0)
    xyz, tracks, _ = complete(s, R, C, X, core, graph, set())
    assert tracks == core
    np.testing.assert_array_equal(xyz, X)


@pytest.mark.parametrize("error", ["pixel", "ray"])
def test_removing_bad_link_endpoint_leaves_unsupported_new_triangle(error):
    s, R, C, X = make_scene(7)
    graph = edges(*TRIANGLE, *OTHER, (0, 3), (1, 6), (6, 4))
    if error == "pixel":
        s.kp[6][0, 1] += 6.1
    else:
        # Low focal length isolates the angular check. The new node is
        # within the six-pixel gate, but its ray differs from 0 by >10°.
        s.K[6, 0, 0] = s.K[6, 1, 1] = 20
        C[6] = C[0]
        s.kp[6] = s.project(6, X - C[6]) + [0, 5.5]
    xyz, tracks, _ = complete(s, R, C, X, [tr(0, 1, 2)], graph, set())
    assert tracks == [tr(0, 1, 2)]
    np.testing.assert_array_equal(xyz, X)


@pytest.mark.parametrize("two_cores", [False, True], ids=["complete", "merge"])
def test_final_pruning_breaks_cross_cycle_and_refits_only_supported_parts(two_cores):
    s, R, C, A = make_scene(8, xyz=(0, 0, 4))
    other, _, _, B = make_scene(8, xyz=(0.04, 0, 4))
    s.kp[3:6] = other.kp[3:6]
    midpoint = (A + B) / 2
    # The second path goes through view 6. It passes both growth and merge
    # gates, but final filtering will exclude it. View 7 is always banned.
    s.kp[6] = s.project(6, midpoint - C[6]) + [0, 3.55]
    graph = edges(*TRIANGLE, *OTHER, (0, 3), (1, 6), (6, 4), (2, 7), (7, 5))
    banned = {(7, 0)}
    core = [tr(0, 1, 2), tr(3, 4, 5)] if two_cores else [tr(0, 1, 2)]
    X = np.vstack([A, B]) if two_cores else A.copy()
    _, changed, _ = complete(s, R, C, X, core, graph, banned)
    assert len(changed) == 1 and sorted(changed[0]) == tr(0, 1, 2, 3, 4, 5, 6)
    # Move the entire coordinate frame to distinguish fresh final-pose fits
    # from cached first-pass coordinates or copies of the merged midpoint.
    shift = np.array([1.0, -0.5, 0.8])
    xyz, tracks, stats = final_associations(
        s, R, C + shift, midpoint + shift, changed, graph, banned, core
    )
    assert stats["direct_rejections"] == 1
    audit = stats["association_audit"]
    assert audit["broken"] == 1 and audit["refitted"] == len(core)
    assert audit["no_core"] == int(not two_cores)
    assert sorted(tracks) == core
    for group, point in zip(core, X):
        np.testing.assert_allclose(xyz[tracks.index(group)], point + shift, atol=1e-10, rtol=0)


def test_releasing_conflicting_growth_allows_real_merge():
    s, R, C, A = make_scene(6)
    s.kp[3] = np.repeat(s.kp[3], 2, axis=0)
    cores = [tr(0, 1, 2), tr(3, 4, 5)]
    graph = edges(*TRIANGLE, *OTHER, (0, 3), (1, 4))
    graph[2, 3] = np.array([[0, 1, 1.0]])
    xyz, groups, stats = complete(s, R, C, np.vstack([A, A]), cores, graph, set())
    assert groups == [tr(0, 1, 2, 3, 4, 5)]
    assert stats["closure"]["retry_merges"] == 1
    np.testing.assert_allclose(xyz, A)


def test_bad_new_ray_does_not_erase_independent_new_cycle():
    s, R, C, X = make_scene(8)
    graph = edges(*TRIANGLE, *OTHER, (0, 3), (1, 6), (6, 4), (2, 7), (1, 7))
    s.K[6, 0, 0] = s.K[6, 1, 1] = 20
    C[6] = C[0]
    s.kp[6] = s.project(6, X - C[6]) + [0, 5.5]
    xyz, groups, _ = complete(s, R, C, X, [tr(0, 1, 2)], graph, set())
    assert groups == [tr(0, 1, 2, 7)]
    np.testing.assert_array_equal(xyz, X)


def test_retry_to_merged_point_must_meet_scaled_completion_threshold():
    s, R, C, X = make_scene(8)
    s.sizes[:] = [320, 240]
    s.K[:, :2] *= 0.5
    for kp in s.kp:
        kp *= 0.5
    s.kp[7][0, 1] += 3.35  # Below four native pixels but above 6 * 240 / 512.
    graph = edges(*TRIANGLE, *OTHER, (0, 3), (1, 4), (1, 7), (2, 7), (0, 6))
    cores = [tr(0, 1, 2), tr(3, 4, 5)]
    for banned in (set(), {(6, 0)}):
        _, groups, _ = complete(s, R, C, np.vstack([X, X]), cores, graph, banned)
        assert groups == [tr(0, 1, 2, 3, 4, 5)]

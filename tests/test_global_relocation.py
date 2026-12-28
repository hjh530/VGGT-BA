"""Synthetic asynchronous streams for transactional, GT-free local BA."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from utils.global_v2.relocation import _split, relocate
from utils.global_v2.scene import project, undistort


def _scene():
    n = 13
    t = np.r_[np.arange(n + 1), np.arange(n) + 0.5]
    refs = np.arange(n + 1)
    targets = np.arange(n + 1, len(t))
    bad = targets[4:6]
    R = Rotation.from_euler("z", t * 1.8, degrees=True).as_matrix()
    centers = np.stack((t * 0.065, t * 0.025, t * 0), axis=1)
    s = SimpleNamespace(
        explicit=True,
        rig=True,
        metric=True,
        scale_observable=True,
        relocation={"reference_sensor_id": "front", "target_sensor_ids": ["side"]},
        views=[
            dict(device_id="rig", sensor_id="front" if i <= n else "side", timestamp=stamp, body_id=i)
            for i, stamp in enumerate(t)
        ],
        ids=101 + 3 * np.arange(len(t)),
        body=np.arange(len(t)),
        sizes=np.tile([640, 512], (len(t), 1)),
        radial=np.zeros(len(t)),
        K=np.tile([[380.0, 0.0, 320.0], [0.0, 380.0, 256.0], [0.0, 0.0, 1.0]], (len(t), 1, 1)),
        cam_ids=[1] * len(t),
        cameras={
            1: SimpleNamespace(
                model="PINHOLE", width=640, height=512, params=[380.0, 380.0, 320.0, 256.0]
            )
        },
    )
    s.Rcb = np.tile(np.eye(3), (len(t), 1, 1))
    s.Rcb[targets] = Rotation.from_euler("y", 8.0, degrees=True).as_matrix()
    lever = np.zeros_like(centers)
    lever[targets] = [0.3, 0.1, 0.04]
    s.tcb = -np.einsum("nij,nj->ni", s.Rcb, lever)
    s.camera_poses = lambda rot, pos: (s.Rcb @ rot, pos + np.einsum("nji,nj->ni", rot, lever))
    s.project = lambda i, x: project(s.K[i], 0.0, x)
    s.rays = lambda i, uv: undistort(s.K[i], s.radial[i], uv)
    xyz = np.random.default_rng(27).uniform([-1.0, -0.5, 3.0], [1.3, 0.6, 6.0], (50, 3))
    rc, cc = s.camera_poses(R, centers)
    s.kp = [s.project(i, (xyz - cc[i]) @ rc[i].T) for i in range(len(t))]
    tracks = [[(int(i), f) for i in refs[:3]] for f in range(len(xyz))]
    links = np.column_stack((np.arange(50), np.arange(50), np.full(50, 0.9)))
    graph = {(int(i), int(j)): links for i in refs[:3] for j in bad}
    graph[0, 1] = graph[1, 2] = graph[2, 0] = links
    noisy = centers.copy()
    noisy[bad] += [0.42, 0.17, 0.02]
    return s, R, noisy, xyz, tracks, graph, bad, centers


def test_asynchronous_nonzero_lever_restores_only_bad_segment():
    s, R, C, X, tracks, edges, bad, truth = _scene()
    r, c, x, out, stats = relocate(s, R, C, X, tracks, edges, set())
    assert stats["changed"] and stats["accepted_segments"] == 1
    np.testing.assert_allclose(r, R, atol=1e-8)
    np.testing.assert_allclose(c, truth, atol=1e-8)
    np.testing.assert_array_equal(x, X)
    assert all(len(t) == 5 for t in out)
    assert all(len(t) == 3 for t in tracks)
    assert np.linalg.norm(C[bad] - truth[bad]) > 0.4
    reports = stats["streams"][0]["attempts"][0]["frames"]
    assert all(r["validation"] == 10 and r["new_cycle_observations"] == 50 for r in reports)


@pytest.mark.parametrize(
    "mode",
    ["absent", "synchronous", "monocular", "unknown_units", "no_scale", "missing_time", "no_reference"],
)
def test_conditions_skip_with_reason(mode):
    s, R, C, X, tracks, edges, _, _ = _scene()
    if mode == "absent":
        s.relocation = {}
    if mode == "synchronous":
        for v in s.views:
            v["timestamp"] = int(v["timestamp"])
    if mode == "monocular":
        s.rig = False
    if mode == "unknown_units":
        s.metric = False
    if mode == "no_scale":
        s.scale_observable = False
    if mode == "missing_time":
        del s.views[3]["timestamp"]
    if mode == "no_reference":
        s.relocation["reference_sensor_id"] = "other"
    _, c, _, out, stats = relocate(s, R, C, X, tracks, edges, set())
    assert stats["status"] == "skipped" and stats["reason"]
    assert not stats["changed"] and out == tracks
    np.testing.assert_array_equal(c, C)


@pytest.mark.parametrize("mode", ["insufficient_support", "no_cycles", "bad_holdout", "banned"])
def test_bad_segment_rolls_back_every_frame(mode):
    s, R, C, X, tracks, edges, bad, _ = _scene()
    banned = set()
    if mode == "insufficient_support":
        tracks = [t[:2] for t in tracks]
    if mode == "no_cycles":
        del edges[1, int(bad[-1])], edges[2, int(bad[-1])]
    if mode == "bad_holdout":
        mask = _split({0: np.column_stack((np.arange(50), np.arange(50)))})[0]
        s.kp[bad[-1]][mask] += 50.0
    if mode == "banned":
        banned = {(int(bad[-1]), f) for f in range(21)}
    r, c, x, out, stats = relocate(s, R, C, X, tracks, edges, banned)
    assert not stats["changed"] and stats["streams"][0]["attempts"][0]["rollback"]
    assert out == tracks
    np.testing.assert_array_equal(r, R)
    np.testing.assert_array_equal(c, C)
    np.testing.assert_array_equal(x, X)


def test_no_single_frame_or_unbounded_segment_repair():
    s, R, C, X, tracks, edges, bad, truth = _scene()
    C[bad[1]] = truth[bad[1]]
    C[-2:, 0] += 0.4
    _, _, _, _, stats = relocate(s, R, C, X, tracks, edges, set())
    assert stats["status"] == "evaluated"
    assert stats["streams"][0]["attempts"] == []


def test_relocation_rolls_back_when_new_cycle_hangs_from_one_bridge():
    s, R, C, X, tracks, graph, bad, _ = _scene()
    # A previously filtered point has a triangle and a tail 2--3. The target
    # frames match view 3 directly, and form a second triangle with that view.
    # PnP has 50 valid correspondences, but no new cycle spans the whole core.
    links = graph[0, 1]
    for f, track in enumerate(tracks):
        track.append((3, f))
    graph[2, 3] = graph[tuple(bad)] = links
    for i in bad:
        for j in range(3):
            del graph[j, i]
        graph[3, i] = links
    r, c, x, out, stats = relocate(s, R, C, X, tracks, graph, set())
    attempt = stats["streams"][0]["attempts"][0]
    assert "0 new cycle-supported observations" in attempt["rollback"]
    assert not stats["changed"] and not stats["accepted_segments"]
    assert out == tracks and all(len(t) == 4 for t in out)
    np.testing.assert_array_equal(r, R)
    np.testing.assert_array_equal(c, C)
    np.testing.assert_array_equal(x, X)

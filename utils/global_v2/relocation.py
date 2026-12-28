"""Optional, transactional localization of asynchronous calibrated rig streams.

Requires true metric observability from the full BA. No GT or image-based
prior is read. Every proposal uses an external fixed map, a per-landmark
holdout shared across the segment and the original verified feature graph.
"""

from collections import defaultdict
from time import perf_counter

import numpy as np
import pycolmap
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from .tracks import close_new, pixel_limit


class _Reject(Exception):
    """Reject a proposal without changing the committed reconstruction."""


def _times(s, views):
    return np.asarray([float(s.views[i]["timestamp"]) for i in views])


def _detect(s, R, C, ref, stream):
    """Interpolate reference camera positions. Rotate lever arm differences by body pose."""
    ref, stream = np.array(ref, int), np.array(stream, int)
    ref = ref[np.argsort(_times(s, ref), kind="stable")]
    stream = stream[np.argsort(_times(s, stream), kind="stable")]
    tr, ts = _times(s, ref), _times(s, stream)
    if len(ref) < 3:
        raise _Reject("too few reference poses")
    if (np.diff(tr) <= 0).any() or (np.diff(ts) <= 0).any():
        raise _Reject("ambiguous duplicate timestamps")
    valid = (ts > tr[0]) & (ts < tr[-1]) & ~np.isin(ts, tr)
    valid &= ~np.isin(s.body[stream], s.body[ref])
    if valid.sum() < 4:
        raise _Reject("insufficient asynchronous coverage or boundary frames")
    _, centers = s.camera_poses(R, C)
    t = ts[valid]
    linear = np.stack([np.interp(t, tr, p) for p in centers[ref].T], axis=1)
    pchip = PchipInterpolator(tr, centers[ref])(t)
    rotations = Slerp(tr, Rotation.from_matrix(R[s.body[ref]]))(t)
    lever = -np.einsum("nji,nj->ni", s.Rcb, s.tcb)
    if not np.allclose(lever[ref], lever[ref[0]], atol=1e-9):
        raise _Reject("reference lever arm is not fixed")
    prediction = pchip + rotations.inv().apply(lever[stream[valid]] - lever[ref[0]])
    error = centers[stream[valid]] - prediction
    size = np.linalg.norm(error, axis=1)
    median = np.median(size)
    mad = np.median(np.abs(size - median))
    base = max(0.05, median + 6 * 1.4826 * mad)
    limit = base + 2 * np.linalg.norm(linear - pchip, axis=1)
    # Excluded synchronous times and gaps in coverage break runs.
    marked = np.zeros(len(stream), bool)
    marked[valid] = size > limit
    starts = np.flatnonzero(marked & ~np.r_[False, marked[:-1]])
    ends = np.flatnonzero(marked & ~np.r_[marked[1:], False])
    index = np.cumsum(valid) - 1
    segments = []
    for a, b in zip(starts, ends):
        if a == b or a == 0 or b == len(stream) - 1 or not valid[a - 1] or not valid[b + 1]:
            continue
        lo, hi = index[a], index[b]
        if (
            np.linalg.norm(error[lo] - error[lo - 1]) <= limit[lo]
            or np.linalg.norm(error[hi + 1] - error[hi]) <= limit[hi]
        ):
            continue
        segments.append(
            [
                (int(stream[i]), prediction[index[i]], size[index[i]], limit[index[i]])
                for i in range(a, b + 1)
            ]
        )
    summary = dict(
        median_m=float(median),
        mad_m=float(mad),
        base_m=float(base),
        asynchronous_frames=int(valid.sum()),
        above_threshold=int(marked.sum()),
    )
    return segments, summary


def _candidates(s, frames, tracks, edges, banned):
    """Only direct matches to landmarks with 3+ times outside the whole segment."""
    excluded = {s.body[i] for i in frames}
    eligible = set()
    owners = {}
    occupied = set()
    for p, track in enumerate(tracks):
        support = set()
        for obs in track:
            i, _ = obs
            owners[obs] = p
            if i in frames:
                occupied.add((p, i))
            if s.body[i] not in excluded:
                support.add(float(s.views[i]["timestamp"]))
        if len(support) >= 3:
            eligible.add(p)
    votes = {i: defaultdict(dict) for i in frames}
    for (i, j), pairs in edges.items():
        if j in frames:
            i, j, pairs = j, i, np.asarray(pairs)[:, [1, 0, 2]]
        if i not in frames or s.body[j] in excluded:
            continue
        for f, g, score in pairs:
            a, b = (i, int(f)), (j, int(g))
            if a in banned or b in banned:
                continue
            p = owners.get(b)
            if p not in eligible or owners.get(a, p) != p:
                continue
            if (p, i) in occupied and a not in owners:
                continue
            by_view = votes[i][p, int(f)]
            by_view[j] = max(float(score), by_view.get(j, -np.inf))
    matches = {}
    for i, table in votes.items():
        # Do not count duplicate links as independent 2D-3D correspondences.
        ranked = sorted(table, key=lambda k: (-len(table[k]), -sum(table[k].values()), k))
        points, features = set(), set()
        selected = []
        for p, f in ranked:
            if p not in points and f not in features:
                points.add(p)
                features.add(f)
                selected.append((p, f))
        if len(selected) < 30:
            raise _Reject(f"view {s.ids[i]} has only {len(selected)} eligible 2D-3D pairs")
        matches[i] = np.asarray(selected, dtype=int)
    return matches


def _split(matches):
    """Partition by landmark before PnP. No point is ever training in a different frame."""
    rng = np.random.default_rng(42)
    holdout = set()
    for pairs in sorted(matches.values(), key=len):
        ids = set(pairs[:, 0].tolist())
        wanted = max(6, int(np.ceil(0.2 * len(ids))))
        left = wanted - len(holdout & ids)
        if left > 0:
            holdout.update(rng.choice(sorted(ids - holdout), size=left, replace=False).tolist())
    masks = {i: np.isin(pairs[:, 0], sorted(holdout)) for i, pairs in matches.items()}
    if any((~mask).sum() < 20 or mask.sum() < 6 for mask in masks.values()):
        raise _Reject("insufficient training or held-out landmarks")
    return masks


def _visible(s, i, xyz, uv, Rbw, center, threshold):
    Rc = s.Rcb[i] @ Rbw
    cam = (xyz - center) @ Rc.T + s.tcb[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        e2 = np.sum((s.project(i, cam) - uv) ** 2, axis=1)
    return (cam[:, 2] > 0.0) & (e2 <= pixel_limit(s, i, threshold) ** 2)


def _local_ba(s, i, X, uv, Rbw, center):
    """One independent six-parameter body block with a fixed external map."""

    def unpack(delta):
        return Rotation.from_rotvec(delta[:3]).as_matrix() @ Rbw, center + delta[3:]

    def residual(delta):
        rot, pos = unpack(delta)
        cam = (X - pos) @ (s.Rcb[i] @ rot).T + s.tcb[i]
        if not (cam[:, 2] > 0).all():
            return np.full(2 * len(X), 1e6)
        e = s.project(i, cam) - uv
        sq = np.sum(e * e, axis=1)
        # Exact block Huber cost with 4 native pixels as the transition.
        scale = np.ones(len(e))
        high = sq > 16.0
        scale[high] = np.sqrt((8.0 * np.sqrt(sq[high]) - 16.0) / sq[high])
        return (e * scale[:, None]).ravel()

    start = perf_counter()
    zero = np.zeros(6)
    initial = 0.5 * float(np.sum(residual(zero) ** 2))
    res = least_squares(residual, zero, method="trf", ftol=1e-5, max_nfev=100)
    if not res.success or not np.isfinite(res.cost) or np.linalg.matrix_rank(res.jac) < 6:
        raise _Reject("local BA failed or rank deficient")
    stats = dict(
        variables="one body rotation and center",
        fixed="map and all other poses",
        solver="scipy.trf",
        loss="block Huber 4 native px",
        evaluations=res.nfev,
        termination=res.message,
        initial_cost=initial,
        final_cost=float(res.cost),
        seconds=perf_counter() - start,
    )
    return *unpack(res.x), stats


def _proposal(s, row, X, pairs, test):
    i, expected, old, threshold = row
    xyz = X[pairs[:, 0]]
    uv = s.kp[i][pairs[:, 1]].astype(float)
    c = s.cameras[s.cam_ids[i]]
    camera = pycolmap.Camera(
        model=c.model, width=int(c.width), height=int(c.height), params=np.asarray(c.params, float)
    )
    opts = dict(
        estimate_focal_length=False, ransac=dict(max_error=float(pixel_limit(s, i, 3)), random_seed=42)
    )
    estimate = pycolmap.estimate_and_refine_absolute_pose(uv[~test], xyz[~test], camera, opts)
    if estimate is None or estimate["num_inliers"] < 20:
        raise _Reject(f"view {s.ids[i]} PnP lacks 20 inliers")
    pose = estimate["cam_from_world"]
    rot = s.Rcb[i].T @ pose.rotation.matrix()
    center = -(s.Rcb[i] @ rot).T @ (pose.translation - s.tcb[i])
    info = dict(
        view_id=int(s.ids[i]),
        correspondences=len(pairs),
        validation=int(test.sum()),
        threshold_m=float(threshold),
        before_m=float(old),
    )

    def check(rotation, position):
        train = ~test & _visible(s, i, xyz, uv, rotation, position, 3)
        good = _visible(s, i, xyz, uv, rotation, position, 6)
        rate = float(good[test].mean())
        bias = np.linalg.norm(position - (s.Rcb[i] @ rotation).T @ s.tcb[i] - expected)
        if train.sum() < 20 or rate < 0.6 or not np.isfinite(bias) or bias > min(threshold, old * 0.5):
            raise _Reject(f"view {s.ids[i]} failed inlier, holdout or offset check")
        return train, good, dict(inliers=int(train.sum()), validation_rate=rate, bias_m=float(bias))

    train, _, info["pnp"] = check(rot, center)
    rot, center, info["local_ba"] = _local_ba(s, i, xyz[train], uv[train], rot, center)
    _, good, info["after_ba"] = check(rot, center)
    return rot, center, pairs[good], info


def _attempt(s, R, C, X, tracks, edges, banned, segment):
    frames = [row[0] for row in segment]
    pairs = _candidates(s, frames, tracks, edges, banned)
    held = _split(pairs)
    r, c = R.copy(), C.copy()
    trial = [list(t) for t in tracks]
    core = {obs for t in tracks for obs in t}
    reports = []
    for row in segment:
        i = row[0]
        b = s.body[i]
        r[b], c[b], additions, stats = _proposal(s, row, X, pairs[i], held[i])
        reports.append(stats)
        for p, f in additions:
            if (i, f) not in core:
                trial[p].append((i, int(f)))
    _, trial, closure = close_new(s, r, c, X, trial, edges, banned, X, tracks)
    counts = defaultdict(int)
    for track in trial:
        for i, f in track:
            if (i, f) not in core:
                counts[i] += 1
    for i, info in zip(frames, reports):
        info["new_cycle_observations"] = counts[i]
        if counts[i] < 20:
            raise _Reject(f"view {s.ids[i]} has only {counts[i]} new cycle-supported observations")
    return r, c, trial, dict(frames=reports, closure=closure)


def relocate(s, R, C, X, tracks, edges, banned):
    """Return revised poses and associations only after a whole segment succeeds."""
    cfg = getattr(s, "relocation", {})
    stats = dict(changed=False, status="skipped", streams=[], accepted_segments=0)

    def skip(reason):
        stats["reason"] = reason
        return R, C, X, tracks, stats

    if not cfg:
        return skip("not explicitly configured")
    if not (s.rig and s.metric and s.explicit):
        return skip("requires calibrated metric rig")
    if not getattr(s, "scale_observable", False):
        return skip("metric scale unobservable in full BA")
    if any(v.get(k) is None for v in s.views for k in ("device_id", "sensor_id", "timestamp")):
        return skip("missing stream IDs or real timestamps")
    if not np.isfinite(_times(s, range(len(s.views)))).all():
        return skip("nonfinite timestamps")
    reference = cfg.get("reference_sensor_id")
    targets = cfg.get("target_sensor_ids")
    if reference is None or not isinstance(targets, list) or not targets:
        return skip("no explicit reference and targets")
    groups = defaultdict(list)
    for i, v in enumerate(s.views):
        groups[str(v["device_id"]), str(v["sensor_id"])].append(i)
    reference = str(reference)
    for (device, sensor), frames in sorted(groups.items()):
        if sensor == reference or sensor not in set(map(str, targets)):
            continue
        report = dict(device_id=device, sensor_id=sensor, attempts=[])
        stats["streams"].append(report)
        try:
            segments, diagnostics = _detect(s, R, C, groups.get((device, reference), []), frames)
        except _Reject as exc:
            report["skipped"] = str(exc)
            continue
        report.update(diagnostics)
        stats["status"] = "evaluated"
        for segment in segments:
            entry = dict(view_ids=[int(s.ids[row[0]]) for row in segment])
            report["attempts"].append(entry)
            try:
                r, c, updated, info = _attempt(s, R, C, X, tracks, edges, banned, segment)
            except (_Reject, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                entry.update(accepted=False, rollback=str(exc))
            else:
                R, C, tracks = r, c, updated
                entry.update(info, accepted=True)
                stats.update(changed=True, status="accepted")
                stats["accepted_segments"] += 1
    if stats["status"] == "skipped":
        return skip("no covered asynchronous target stream")
    return R, C, X, tracks, stats

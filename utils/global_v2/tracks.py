"""Feature identities, cycle-supported tracks, and geometric cleaning for global_v2.

All feature references are (view row, original feature index). Only verified
matches are edges. Flat offsets below are temporary array indices, never IDs.
Coordinates and reprojection errors are in native image pixels.
"""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


_COS5 = np.cos(np.deg2rad(5.0))
_BATCH = 65536


def _offsets(scene):
    return np.cumsum([0] + [len(k) for k in scene.kp], dtype=np.int64)


def _graph_budget(scene, edges):
    # Verified graph, CSR conversion, owner arrays, track identities, per-view
    # union masks and a bounded block of 3x3 projection/triangulation systems.
    n, m = sum(map(len, scene.kp)), sum(map(len, edges.values()))
    estimate = (
        getattr(scene, "base", 0)
        + n * (384 + (len(scene.kp) + 7) // 8)
        + m * 224
        + min(n, _BATCH) * 1024
    )
    if hasattr(scene, "budget"):
        scene.budget(estimate, "feature graph and bounded geometric batches")
    return estimate


def _links(scene, edges, stats, banned=(), *, work=False):
    """Canonicalize, collapse duplicate measurements and keep the best score."""
    offsets = _offsets(scene)
    blocks = defaultdict(list)
    ids = scene.ids
    forbidden = np.zeros(offsets[-1], bool)
    for i, f in banned:
        if 0 <= i < len(ids) and 0 <= f < len(scene.kp[i]):
            forbidden[offsets[i] + f] = True
    stats.update(self_or_same_view=0, duplicate_edges=0, banned_edges=0, invalid_edges=0)
    for (i, j), rows in edges.items():
        if not len(rows):
            continue
        if not (0 <= i < len(ids) and 0 <= j < len(ids)):
            if work:
                stats["invalid_edges"] += len(rows)
                continue
            raise ValueError("Matching graph refers to unknown view")
        if i == j:
            stats["self_or_same_view"] += len(rows)
            continue
        rows = np.asarray(rows)
        if work and rows.ndim == 2 and rows.shape[1] == 3:
            keys = rows[:, :2]
            usable = (
                np.isfinite(rows).all(1)
                & (keys >= 0).all(1)
                & (keys < [len(scene.kp[i]), len(scene.kp[j])]).all(1)
                & (keys == np.floor(keys)).all(1)
            )
            stats["invalid_edges"] += int((~usable).sum())
            rows = rows[usable]
            if not len(rows):
                continue
        if rows.ndim != 2 or rows.shape[1] != 3 or not np.isfinite(rows).all():
            raise ValueError("Expected finite (feature_i, feature_j, score) rows")
        if ids[i] > ids[j]:
            i, j, rows = j, i, rows[:, [1, 0, 2]]
        blocks[i, j].append(rows)
    for i, j in sorted(blocks, key=lambda ij: (ids[ij[0]], ids[ij[1]])):
        rows = np.concatenate(blocks[i, j])
        pairs = rows[:, :2].astype(np.int64)
        if (
            not np.array_equal(pairs, rows[:, :2])
            or (pairs < 0).any()
            or (pairs >= [len(scene.kp[i]), len(scene.kp[j])]).any()
        ):
            raise ValueError("Matching graph refers to unknown feature")
        order = np.lexsort((-rows[:, 2], pairs[:, 1], pairs[:, 0]))
        unique = np.r_[True, (np.diff(pairs[order], axis=0) != 0).any(axis=1)]
        stats["duplicate_edges"] += int((~unique).sum())
        order = order[unique]
        order = order[np.argsort(-rows[order, 2], kind="stable")]
        nodes = pairs[order] + offsets[[i, j]]
        denied = forbidden[nodes].any(axis=1)
        stats["banned_edges"] += int(denied.sum())
        yield nodes[~denied]


def _conflict_free(scene, edges, stats):
    """Union by size. Track membership bitsets represent views, not bodies."""
    offsets = _offsets(scene)
    parent = [-1] * int(offsets[-1])
    views = []
    for i, kp in enumerate(scene.kp):
        views.extend([1 << i] * len(kp))

    def root(u):
        while parent[u] >= 0:
            if parent[parent[u]] >= 0:
                parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    merged = redundant = conflicts = 0
    accepted = []
    for links in _links(scene, edges, stats):
        keep = np.ones(len(links), bool)
        for k, (u, v) in enumerate(links.tolist()):
            a, b = root(u), root(v)
            if a == b:
                redundant += 1
            elif views[a] & views[b]:
                keep[k] = False
                conflicts += 1
            else:
                if parent[a] > parent[b]:
                    a, b = b, a
                parent[a] += parent[b]
                parent[b] = a
                views[a] |= views[b]
                views[b] = 0
                merged += 1
        accepted.append(links[keep])
    stats.update(merged_edges=merged, redundant_edges=redundant, view_conflicts=conflicts)
    return np.concatenate(accepted) if accepted else np.empty((0, 2), np.int64)


def _adjacency(n, links):
    # The symmetric adjacency stores undirected edge indices, including index 0.
    edge = np.tile(np.arange(len(links), dtype=np.int32), 2)
    u, v = links.T
    return csr_matrix((edge, (np.r_[u, v], np.r_[v, u])), shape=(n, n))


def _nonbridges(graph):
    """Iterative Tarjan DFS, safe on long tracks. Assumes simple undirected CSR."""
    indptr, indices, edges = graph.indptr, graph.indices, graph.data
    tin = [-1] * graph.shape[0]
    low = tin.copy()
    keep = np.ones(graph.nnz // 2, bool)
    clock = 0
    for start in np.flatnonzero(np.diff(indptr)):
        if tin[start] != -1:
            continue
        tin[start] = low[start] = clock
        clock += 1
        stack = [(start, -1, int(indptr[start]))]
        while stack:
            u, incoming, pos = stack[-1]
            if pos == indptr[u + 1]:
                stack.pop()
                if stack:
                    parent = stack[-1][0]
                    if low[u] > tin[parent]:
                        keep[incoming] = False
                    low[parent] = min(low[parent], low[u])
                continue
            stack[-1] = (u, incoming, pos + 1)
            e = int(edges[pos])
            if e == incoming:
                continue
            v = int(indices[pos])
            if tin[v] >= 0:
                low[u] = min(low[u], tin[v])
            else:
                tin[v] = low[v] = clock
                clock += 1
                stack.append((v, e, int(indptr[v])))
    return keep


def _cycle_groups(graph, links):
    """Connected components after cutting bridges, with explicit cycle rank."""
    keep = _nonbridges(graph)
    if not keep.any():
        return [], len(keep)
    u, v = links[keep].T
    sub = csr_matrix((np.ones(len(u), np.int8), (u, v)), shape=graph.shape)
    count, labels = connected_components(sub, directed=False)
    V = np.bincount(labels, minlength=count)
    E = np.bincount(labels[u], minlength=count)
    active = np.flatnonzero(((V >= 3) & (E - V + 1 >= 1))[labels])
    active = active[np.argsort(labels[active], kind="stable")]
    split = np.flatnonzero(np.diff(labels[active])) + 1
    return np.split(active, split), int((~keep).sum())


def _induced_cycles(graph, nodes):
    """An induced subgraph can contain new bridges after removing outliers."""
    local = {int(node): k for k, node in enumerate(nodes)}
    links = [
        (k, local[v])
        for u, k in local.items()
        for v in graph.indices[graph.indptr[u] : graph.indptr[u + 1]]
        if v in local and k < local[v]
    ]
    if len(links) < 3:
        return []
    links = np.asarray(links)
    groups, _ = _cycle_groups(_adjacency(len(nodes), links), links)
    return [nodes[group] for group in groups]


def _normalize(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, n, out=np.full_like(v, np.nan, dtype=float), where=n > 0)


def _parallax(d, degrees):
    """Test the maximum angle over all pairs in each (batch, N, 3) block."""
    threshold = np.cos(np.deg2rad(degrees))
    ok = np.zeros(len(d), bool)
    # Bound temporary space even for a single track with thousands of views.
    for i in range(0, d.shape[1], 32):
        if ok.all():
            break
        dots = d[:, i : i + 32] @ d.swapaxes(-1, -2)
        ok |= np.min(dots, axis=(1, 2)) <= threshold
    return ok


def _triangulate(d, centers):
    """Per-track least squares intersection of world rays. NaN denotes failure."""
    M = len(d[0])
    A = M * np.eye(3) - d.swapaxes(-1, -2) @ d
    b = (centers - d * np.sum(d * centers, axis=-1, keepdims=True)).sum(axis=1)
    valid = np.isfinite(A).all(axis=(1, 2)) & np.isfinite(b).all(axis=1)
    eig = np.linalg.eigvalsh(A[valid])
    valid[valid] = eig[:, 0] > 1e-9 * eig[:, 2]
    valid &= _parallax(d, 1.5)
    X = np.full((len(d), 3), np.nan)
    X[valid] = np.linalg.solve(A[valid], b[valid, :, None])[:, :, 0]
    return X


def _agreement(X, d, centers, forward):
    rays = X[:, None, :] - centers
    cosine = np.sum(_normalize(rays) * d, axis=-1)
    valid = (np.sum(rays * forward, axis=-1) > 0) & (cosine >= _COS5)
    return valid, cosine


def _consensus(d, centers, forward):
    """Return a strict subset, or None. A rejected fit must never recurse on itself."""
    n = len(d)
    sample = np.linspace(0, n - 1, min(n, 12), dtype=int)
    pairs = np.array(list(combinations(sample, 2)))
    hypotheses = np.vstack(
        (_triangulate(d[None], centers[None]), _triangulate(d[pairs], centers[pairs]))
    )
    valid, cosine = _agreement(hypotheses, d, centers, forward)
    counts = valid.sum(axis=1)
    cost = np.where(valid, 1.0 - cosine, 0.0).sum(axis=1)
    for idx in np.lexsort((cost, -counts)):
        if counts[idx] < 3:
            break
        members = np.flatnonzero(valid[idx])
        while len(members) >= 3:
            X = _triangulate(d[None, members], centers[None, members])
            inlier, _ = _agreement(X, d[members], centers[members], forward[members])
            if inlier.all():
                if len(members) < n:
                    return members
                break
            members = members[inlier[0]]
    return None


def _chunks(groups):
    by_size = defaultdict(list)
    for nodes in groups:
        by_size[len(nodes)].append(nodes)
    for length, rows in by_size.items():
        step = max(1, _BATCH // length)
        for start in range(0, len(rows), step):
            yield np.asarray(rows[start : start + step], dtype=np.int64)


def build_tracks(scene, R, C, edges):
    """Build tracks from verified correspondences only. No depth used here."""
    stats = dict(estimated_peak_bytes=_graph_budget(scene, edges))
    links = _conflict_free(scene, edges, stats)
    offsets = _offsets(scene)
    graph = _adjacency(offsets[-1], links)
    pending, bridges = _cycle_groups(graph, links)
    stats.update(bridges=bridges, cycle_components=len(pending), split_attempts=0)
    Rc, Cc = scene.camera_poses(R, C)
    dirs = np.empty((offsets[-1], 3))
    for i, kp in enumerate(scene.kp):
        if len(kp):
            dirs[offsets[i] : offsets[i + 1]] = scene.rays(i, kp) @ Rc[i]
    tracks = []
    while pending:
        smaller = []
        for nodes in _chunks(pending):
            ii = np.searchsorted(offsets, nodes, side="right") - 1
            order = np.argsort(np.asarray(scene.ids)[ii], axis=1, kind="stable")
            nodes = np.take_along_axis(nodes, order, axis=1)
            ii = np.take_along_axis(ii, order, axis=1)
            d, centers, forward = dirs[nodes], Cc[ii], Rc[ii, 2]
            X = _triangulate(d, centers)
            ok = _agreement(X, d, centers, forward)[0].all(axis=1)
            for views, features in zip(ii[ok].tolist(), (nodes[ok] - offsets[ii[ok]]).tolist()):
                tracks.append(list(zip(views, features)))
            if nodes.shape[1] < 4:
                continue
            for row in np.flatnonzero(~ok):
                stats["split_attempts"] += 1
                subset = _consensus(d[row], centers[row], forward[row])
                if subset is not None:
                    for group in (nodes[row, subset], np.delete(nodes[row], subset)):
                        if len(group) >= 3:
                            smaller.extend(_induced_cycles(graph, group))
        pending = smaller
    stats.update(tracks=len(tracks), observations=sum(map(len, tracks)))
    return tracks, stats


def _batches(tracks):
    start = count = 0
    for k, track in enumerate(tracks):
        if count + len(track) > _BATCH and k > start:
            yield start, k
            start, count = k, 0
        count += len(track)
    if start < len(tracks):
        yield start, len(tracks)


def _flatten(tracks):
    counts = np.fromiter(map(len, tracks), dtype=np.int64)
    point = np.repeat(np.arange(len(counts)), counts)
    pairs = np.asarray([obs for track in tracks for obs in track], dtype=np.int64)
    return point, pairs[:, 0], pairs[:, 1]


def _measure(scene, ii, ff, depth=False):
    """Group by view for camera-specific unprojection and depth sampling."""
    uv = np.empty((len(ii), 2))
    q = np.empty((len(ii), 3))
    z, p = np.empty(len(ii)), np.empty(len(ii))
    order = np.argsort(ii, kind="stable")
    for loc in np.split(order, np.flatnonzero(np.diff(ii[order])) + 1):
        i = int(ii[loc[0]])
        uv[loc] = scene.kp[i][ff[loc]]
        q[loc] = scene.rays(i, uv[loc])
        if depth:
            z[loc], p[loc] = scene.depth_samples(i, uv[loc])
    return uv, q, z, p


def depth_weights(z, p):
    """z is camera-axis depth. p must already have been mapped to probability."""
    z, p = np.broadcast_arrays(np.asarray(z, float), np.asarray(p, float))
    valid = (z > 0) & np.isfinite(z) & np.isfinite(p)
    w = np.zeros_like(z)
    w[valid] = np.clip(p[valid], 0.05, 1.0) / (0.05 * z[valid]) ** 2
    return w


def _fuse(point, n, centers, d, qz, z, p, keep):
    w = depth_weights(z, p)
    valid = keep & (w > 0) & np.isfinite(d).all(axis=1) & (qz > 0)
    xyz = centers[valid] + d[valid] * (z[valid] / qz[valid])[:, None]
    weight = np.bincount(point[valid], w[valid], minlength=n)
    count = np.bincount(point[valid], minlength=n)
    total = np.stack(
        [np.bincount(point[valid], w[valid] * column, minlength=n) for column in xyz.T], axis=1
    )
    return total / np.where(weight[:, None] > 0, weight[:, None], np.nan), count


def _percentiles(errors):
    a = np.concatenate(errors) if errors else np.empty(0)
    a = a[np.isfinite(a)]
    if not len(a):
        return {}
    return dict(zip(("median", "p90", "max"), np.percentile(a, [50, 90, 100]).tolist()))


def _angles(cosine):
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _depth_stage(scene, R, C, tracks, initial):
    Rc, Cc = scene.camera_poses(R, C)
    points = np.empty((len(tracks), 3))
    kept = []
    before, after = [], []
    stats = dict(
        input_tracks=len(tracks),
        input_observations=sum(map(len, tracks)),
        missing_depth=0,
        insufficient_depth=0,
        insufficient_observations=0,
        nonfinite=0,
        nonpositive_z=0,
        backward=0,
        angle_over_5=0,
    )
    for start, stop in _batches(tracks):
        chunk = tracks[start:stop]
        point, ii, ff = _flatten(chunk)
        _, q, z, p = _measure(scene, ii, ff, depth=True)
        d = np.einsum("ni,nij->nj", q, Rc[ii])
        centers = Cc[ii]
        stats["missing_depth"] += int(((z <= 0) | ~np.isfinite(z) | ~np.isfinite(p)).sum())
        keep = np.ones(len(point), bool)
        if initial is not None:
            # Evaluate once against X0, then re-fuse without a second rejection pass.
            v = initial[start:stop][point] - centers
            cosine = np.sum(_normalize(v) * d, axis=1)
            before.append(_angles(cosine))
            checks = [
                ("nonfinite", np.isfinite(cosine)),
                ("nonpositive_z", (v * Rc[ii, 2]).sum(axis=1) > 0),
                ("backward", cosine > 0),
                ("angle_over_5", cosine >= _COS5),
            ]
            for reason, good in checks:
                stats[reason] += int((keep & ~good).sum())
                keep &= good
        xyz, support = _fuse(point, len(chunk), centers, d, q[:, 2], z, p, keep)
        minimum = 2 if initial is None else 3
        enough = np.bincount(point[keep], minlength=len(chunk)) >= minimum
        stats["insufficient_observations"] += int((~enough).sum())
        stats["insufficient_depth"] += int((enough & (support < minimum)).sum())
        good = enough & (support >= minimum) & np.isfinite(xyz).all(axis=1)
        use = keep & good[point]
        new_ray = _normalize(xyz[point[use]] - centers[use])
        after.append(_angles(np.sum(new_ray * d[use], axis=1)))
        points[len(kept) : len(kept) + good.sum()] = xyz[good]
        offset = 0
        for flag, track in zip(good, chunk):
            if flag:
                kept.append([obs for obs, ok in zip(track, keep[offset : offset + len(track)]) if ok])
            offset += len(track)
    stats.update(
        tracks=len(kept),
        observations=sum(map(len, kept)),
        angle_before_deg=_percentiles(before),
        angle_after_deg=_percentiles(after),
    )
    return points[: len(kept)].copy(), kept, stats


def depth_initialization(scene, R, C, tracks):
    return _depth_stage(scene, R, C, tracks, None)


def prefilter(scene, R, C, X, tracks):
    return _depth_stage(scene, R, C, tracks, np.asarray(X))


def initialize(scene, R, C, tracks):
    X, tracks, init_stats = depth_initialization(scene, R, C, tracks)
    X, tracks, stats = prefilter(scene, R, C, X, tracks)
    stats["initialization"] = init_stats
    return X, tracks, stats


def pixel_limit(scene, ii, pixels_at_512):
    return pixels_at_512 * (np.min(np.asarray(scene.sizes)[ii], axis=-1) / 512.0)


def _project(scene, Rc, Cc, ii, X):
    """Vectorized PINHOLE / SIMPLE_PINHOLE / SIMPLE_RADIAL projection."""
    camera = np.einsum("nij,nj->ni", Rc[ii], X - Cc[ii])
    z = camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        norm = camera[:, :2] / z[:, None]
        radial = 1.0 + np.asarray(scene.radial)[ii] * np.sum(norm**2, axis=1)
        xy = np.stack((scene.K[ii, 0, 0], scene.K[ii, 1, 1]), axis=1)
        uv = norm * xy * radial[:, None] + scene.K[ii, :2, 2]
    return uv, camera


def projection_jacobian(scene, Rc, ii, camera):
    """Projection derivative w.r.t. world XYZ, including SIMPLE_RADIAL."""
    z = camera[:, 2:3]
    xy = camera[:, :2] / z
    k = np.asarray(scene.radial)[ii]
    scale = 1.0 + k * np.sum(xy**2, axis=1)
    radial = scale[:, None, None] * np.eye(2) + 2 * k[:, None, None] * xy[:, :, None] * xy[:, None, :]
    lens = scene.K[ii, :2, :2] @ radial
    normalized = (Rc[ii, :2] - xy[:, :, None] * Rc[ii, 2:3]) / z[:, :, None]
    return lens @ normalized


def _uncertainty(scene, Rc, Cc, ii, camera, X, point, squared):
    J = projection_jacobian(scene, Rc, ii, camera)
    starts = np.r_[0, np.flatnonzero(np.diff(point)) + 1]
    lengths = np.diff(np.r_[starts, len(point)])
    H = np.add.reduceat(
        (J.swapaxes(-1, -2) @ J) / np.maximum(1.0, squared[:, None, None]), starts, axis=0
    )
    baseline = X - np.add.reduceat(Cc[ii], starts, axis=0) / lengths[:, None]
    h = _normalize(baseline)
    good = np.isfinite(H).all(axis=(1, 2)) & np.isfinite(h).all(axis=1)
    eig = np.linalg.eigvalsh(H[good])
    good[good] = eig[:, 0] > 1.0e-12 * eig[:, -1]
    solved = np.linalg.solve(H[good], h[good, :, None])[:, :, 0]
    sigma = np.full(len(X), np.inf)
    sigma[good] = np.sqrt(np.sum(solved * h[good], axis=1))
    return sigma, np.linalg.norm(baseline, axis=-1)


def _bucket_mask(sigma, ranges, lengths, metric):
    """Model-scale runs replace the metre with the median scene range."""
    valid = np.isfinite(sigma) & (sigma > 0)
    unit = float(np.median(ranges[valid])) if valid.any() and not metric else 1.0
    stats = dict(
        unit="m" if metric else "median_scene_range",
        unit_scale=unit,
        degenerate=int((~valid).sum()),
        buckets={},
    )
    keep = np.zeros(len(lengths), bool)
    for count in range(2, 11):
        bucket = valid & (np.minimum(lengths, 10) == count)
        sample = sigma[bucket & (sigma <= 10.0 * unit)]
        # Nearest order statistic. Interpolation used to discard even the
        # largest member of a three-point bucket.
        k = int(np.floor(0.98 * (len(sample) - 1) + 0.5)) if len(sample) else None
        threshold = float(np.partition(sample, k)[k]) if k is not None else None
        if threshold is not None:
            keep |= bucket & (sigma <= threshold)
        stats["buckets"][str(count) if count < 10 else "10+"] = dict(
            n=int(bucket.sum()),
            samples=len(sample),
            p98_native=threshold,
            order_index=k,
            removed=int((bucket & ~keep).sum()),
        )
    return keep, stats


def _enough_parallax(direction, point, n):
    """Grouped pairwise test without a dense global observation matrix."""
    counts = np.bincount(point, minlength=n)
    starts = np.cumsum(counts) - counts
    out = np.zeros(n, bool)
    for length in np.unique(counts):
        if length < 2:
            continue
        rows = np.flatnonzero(counts == length)
        loc = starts[rows, None] + np.arange(length)
        out[rows] = _parallax(direction[loc], 2.0)
    return out


def filter_points(scene, R, C, X, tracks, stage):
    """Clean GP, first BA or final output. Only directly rejected BA features are banned."""
    if stage not in ("gp", "first", "final"):
        raise ValueError(f"Unknown clean-up stage {stage}")
    if len(X) != len(tracks):
        raise ValueError("XYZ and track counts disagree")
    Rc, Cc = scene.camera_poses(R, C)
    X = np.asarray(X, float).reshape(-1, 3)
    retained = []
    selected = []
    sigma, ranges = [], []
    banned = set()
    minimum = 2 if stage == "gp" else 3
    stats = dict(
        input_tracks=len(tracks),
        input_observations=sum(map(len, tracks)),
        invalid_ids=0,
        direct_rejections=0,
        too_short=0,
        low_parallax=0,
    )
    for start, stop in _batches(tracks):
        chunk = []
        rows = []
        for row in range(start, stop):
            source = tracks[row]
            valid = [(i, f) for i, f in source if 0 <= i < len(scene.kp) and 0 <= f < len(scene.kp[i])]
            stats["invalid_ids"] += len(source) - len(valid)
            if valid:
                rows.append(row)
                chunk.append(valid)
        if not rows:
            continue
        point, ii, ff = _flatten(chunk)
        xyz = X[rows]
        uv, q, _, _ = _measure(scene, ii, ff)
        d = np.einsum("ni,nij->nj", q, Rc[ii])
        projected, cam = _project(scene, Rc, Cc, ii, xyz[point])
        squared = np.sum((projected - uv) ** 2, axis=1)
        geometric = _normalize(xyz[point] - Cc[ii])
        keep = (cam[:, 2] > 0) & np.isfinite(squared) & np.isfinite(d).all(axis=1)
        if stage == "gp":
            keep &= np.sum(d * geometric, axis=1) >= _COS5
        else:
            keep &= squared <= pixel_limit(scene, ii, 6 if stage == "first" else 3) ** 2
        stats["direct_rejections"] += int((~keep).sum())
        if stage == "first":
            banned.update(zip(ii[~keep].tolist(), ff[~keep].tolist()))
        enough = np.bincount(point[keep], minlength=len(rows)) >= minimum
        ok = enough & _enough_parallax(geometric[keep], point[keep], len(rows))
        if stage == "final":
            ok &= _enough_parallax(d[keep], point[keep], len(rows))
        stats["too_short"] += int((~enough).sum())
        stats["low_parallax"] += int((enough & ~ok).sum())
        if stage == "gp" and ok.any():
            sel = keep & ok[point]
            s, r = _uncertainty(scene, Rc, Cc, ii[sel], cam[sel], xyz[ok], point[sel], squared[sel])
            sigma.append(s)
            ranges.append(r)
        offset = 0
        for k, track in enumerate(chunk):
            if ok[k]:
                selected.append(rows[k])
                retained.append(
                    [obs for obs, flag in zip(track, keep[offset : offset + len(track)]) if flag]
                )
            offset += len(track)
    if sigma:
        lengths = np.fromiter(map(len, retained), dtype=np.int64)
        ok, stats["uncertainty"] = _bucket_mask(
            np.concatenate(sigma), np.concatenate(ranges), lengths, scene.metric
        )
        retained = [t for t, good in zip(retained, ok) if good]
        selected = [i for i, good in zip(selected, ok) if good]
    obs_count = sum(map(len, retained))
    stats.update(
        tracks=len(retained),
        observations=obs_count,
        banned=len(banned),
        changed=len(retained) != len(tracks) or obs_count != stats["input_observations"],
    )
    return X[selected], retained, banned, stats


def _owners(scene, tracks, offsets):
    owner = np.full(offsets[-1], -1, dtype=np.int64)
    views = []
    for p, track in enumerate(tracks):
        members = set()
        for i, f in track:
            if not (0 <= i < len(scene.kp) and 0 <= f < len(scene.kp[i])):
                raise ValueError("Track contains an invalid feature ID")
            if i in members or owner[offsets[i] + f] >= 0:
                raise ValueError("Duplicate view in track or feature assigned twice")
            members.add(i)
            owner[offsets[i] + f] = p
        views.append(members)
    return owner, views


def _work_graph(scene, edges, banned, stats):
    blocks = list(_links(scene, edges, stats, banned, work=True))
    return np.concatenate(blocks) if blocks else np.empty((0, 2), np.int64)


def complete_merge(scene, R, C, X, tracks, edges, banned):
    """Grow existing points over true associations, then merge consistent pairs."""
    Rc, Cc = scene.camera_poses(R, C)
    X = np.array(X, dtype=float, copy=True).reshape(-1, 3)
    tracks = [list(t) for t in tracks]
    stats = dict(
        input_tracks=len(tracks),
        input_observations=sum(map(len, tracks)),
        estimated_peak_bytes=_graph_budget(scene, edges),
    )
    offsets = _offsets(scene)
    owner, views = _owners(scene, tracks, offsets)
    links = _work_graph(scene, edges, banned, stats)
    uv = np.concatenate(scene.kp)
    # A frontier avoids revisiting already exhausted links. Each candidate
    # must match an assigned feature of this exact point, even after growth.
    graph = _adjacency(offsets[-1], links)
    frontier = np.flatnonzero((owner >= 0) & (np.diff(graph.indptr) > 0))
    added = rejected_pixels = 0
    while len(frontier):
        new_nodes = []
        for batch in range(0, len(frontier), _BATCH):
            src = frontier[batch : batch + _BATCH]
            degrees = graph.indptr[src + 1] - graph.indptr[src]
            start = graph.indptr[src] - (np.cumsum(degrees) - degrees)
            edge = np.repeat(start, degrees) + np.arange(degrees.sum())
            dst = graph.indices[edge]
            free = owner[dst] < 0
            dst = dst[free]
            proposals = np.repeat(owner[src], degrees)[free]
            if not len(dst):
                continue
            for offset in range(0, len(dst), _BATCH):
                loc = slice(offset, offset + _BATCH)
                nodes = dst[loc]
                pp = proposals[loc]
                ii = np.searchsorted(offsets, nodes, side="right") - 1
                pred, cam = _project(scene, Rc, Cc, ii, X[pp])
                error = np.sum((pred - uv[nodes]) ** 2, axis=1)
                valid = (cam[:, 2] > 0) & (error <= pixel_limit(scene, ii, 6) ** 2)
                rejected_pixels += int((~valid).sum())
                for k in np.flatnonzero(valid):
                    p, node, i = int(pp[k]), int(nodes[k]), int(ii[k])
                    if owner[node] >= 0 or i in views[p]:
                        continue
                    tracks[p].append((i, int(node - offsets[i])))
                    views[p].add(i)
                    owner[node] = p
                    new_nodes.append(node)
                    added += 1
        frontier = np.asarray(new_nodes, dtype=np.int64)

    # For each pair of tracks retain a witness edge. Read its current owners
    # again when merging because a previous merge may have changed both IDs.
    a, b = owner[links].T
    possible = (a >= 0) & (b >= 0) & (a != b)
    candidates = links[possible]
    pairs = np.sort(owner[candidates], axis=1)
    _, witness = np.unique(pairs, return_index=True, axis=0)
    merged = conflicts = inconsistent = 0
    witnesses = []
    for u, v in candidates[np.sort(witness)]:
        a, b = int(owner[u]), int(owner[v])
        if a == b:
            continue
        if not views[a].isdisjoint(views[b]):
            conflicts += 1
            continue
        n, m = len(tracks[a]), len(tracks[b])
        proposed = (n * X[a] + m * X[b]) / (n + m)
        ii, ff = np.asarray(tracks[a] + tracks[b], dtype=np.int64).T
        pred, camera = _project(scene, Rc, Cc, ii, proposed[None])
        e2 = np.sum((pred - uv[offsets[ii] + ff]) ** 2, axis=1)
        if not ((camera[:, 2] > 0) & (e2 <= 4.0**2)).all():
            inconsistent += 1
            continue
        witness_keys = []
        for node in (u, v):
            view = int(np.searchsorted(offsets, node, side="right") - 1)
            witness_keys.append((view, int(node - offsets[view])))
        witnesses.append(dict(edge=witness_keys, right=tracks[b][0]))
        owner[offsets[ii[n:]] + ff[n:]] = a
        tracks[a].extend(tracks[b])
        tracks[b].clear()
        views[a].update(views[b])
        views[b].clear()
        X[a] = proposed
        merged += 1
    remaining = [i for i, t in enumerate(tracks) if t]
    stats.update(
        growth_pixel_rejected_edges=rejected_pixels,
        provisional=True,
        proposed=added,
        merge_witnesses=witnesses,
        merge_attempts=merged + inconsistent + conflicts,
        added=added,
        merged=merged,
        merge_view_conflicts=conflicts,
        merge_inconsistent=inconsistent,
        changed=bool(added or merged),
        tracks=len(remaining),
        observations=sum(map(len, tracks)),
    )
    return X[remaining], [tracks[i] for i in remaining], stats


def _legacy_close(scene, X, tracks, edges, banned, core):
    """Keep new observations incident to non-bridges in their own point graph."""
    stats = dict(estimated_peak_bytes=_graph_budget(scene, edges))
    offsets = _offsets(scene)
    owner, _ = _owners(scene, tracks, offsets)
    links = _work_graph(scene, edges, banned, stats)
    a, b = owner[links].T
    local = links[(a >= 0) & (a == b)]
    keep = np.zeros(len(owner), bool)
    keep[local[_nonbridges(_adjacency(len(owner), local))]] = True
    for i, f in core:
        if owner[offsets[i] + f] < 0:
            raise ValueError("A previously retained core observation was lost")
        keep[offsets[i] + f] = True
    if any(owner[offsets[i] + f] >= 0 for i, f in banned):
        raise ValueError("Banned feature re-entered the model")
    result = [[(i, f) for i, f in track if keep[offsets[i] + f]] for track in tracks]
    before = sum(map(len, tracks))
    after = sum(map(len, result))
    if any(not track for track in result):
        raise ValueError("Completion produced a point with no core observations")
    stats.update(
        input_observations=before,
        observations=after,
        core=len(core),
        new_on_cycles=after - len(core),
        pruned=before - after,
        tracks=len(result),
        changed=before != after,
    )
    return X, result, stats


class _AssociationCheck:
    """Read-only induced graph and joint ray checks at the current BA poses."""

    def __init__(self, scene, R, C, edges, banned, stats):
        self.s = scene
        self.rc, self.cc = scene.camera_poses(R, C)
        self.offsets = _offsets(scene)
        self.graph = _adjacency(self.offsets[-1], _work_graph(scene, edges, banned, stats))
        self.stats = stats

    def components(self, track):
        ii, ff = np.asarray(track, dtype=int).T
        nodes = self.offsets[ii] + ff
        blocks = _induced_cycles(self.graph, nodes)
        # Isolated nodes have no label and cannot support any modification.
        obs = dict(zip(nodes, track))
        return [{obs[node] for node in group} for group in blocks]

    def rays(self, track):
        ii, ff = np.asarray(track, dtype=int).T
        _, q, _, _ = _measure(self.s, ii, ff)
        return np.einsum("ni,nij->nj", q, self.rc[ii]), self.cc[ii], self.rc[ii, 2]

    def joint(self, track):
        """The fit is a validator. Only final splitting may publish a new fit."""
        if len(track) < 3:
            return None
        d, centers, forward = self.rays(track)
        xyz = _triangulate(d[None], centers[None])
        if np.isfinite(xyz).all() and _agreement(xyz, d, centers, forward)[0].all():
            return xyz[0]
        return None

    def invalid(self, track, xyz, merge):
        if not np.isfinite(xyz).all():
            return set(track)
        ii, ff = np.asarray(track, dtype=int).T
        uv, camera = _project(self.s, self.rc, self.cc, ii, xyz[None])
        squared = np.sum((uv - [self.s.kp[i][f] for i, f in track]) ** 2, axis=1)
        limit = 4.0 if merge else pixel_limit(self.s, ii, 6)
        bad = ~(np.isfinite(squared) & (camera[:, 2] > 0) & (squared <= limit**2))
        return {track[k] for k in np.flatnonzero(bad)}


def _provenance(track, origin, cores):
    """Growth appends to each intact core. Every merge concatenates these runs."""
    sources = {}
    start = 0
    while start < len(track):
        p = origin.get(track[start])
        if p is None or track[start : start + len(cores[p])] != cores[p]:
            raise ValueError("Invalid candidate provenance. Recompute from first")
        start += len(cores[p])
        while start < len(track) and track[start] not in origin:
            sources[track[start]] = p
            start += 1
    return sources


def validate_proposal(scene, X, tracks, core_xyz, cores, edges, banned, proposal):
    """Cross-check a restored provisional state against the frozen first pass."""
    offsets = _offsets(scene)
    _owners(scene, cores, offsets)
    owner, _ = _owners(scene, tracks, offsets)
    origin = {o: p for p, core in enumerate(cores) for o in core}
    present = {o for t in tracks for o in t}
    witnesses = proposal.get("merge_witnesses", [])
    if (
        not present.issuperset(origin)
        or not present.isdisjoint(banned)
        or len(cores) - len(tracks) != len(witnesses)
        or X.shape != (len(tracks), 3)
    ):
        raise ValueError("Candidate coverage mismatch, recompute from first")
    cuts = set()
    for t, x in zip(tracks, X):
        added = _provenance(t, origin, cores)
        sources = [origin.get(o, added.get(o)) for o in t]
        cuts.update(cores[p][0] for p in set(sources[1:]) if p != sources[0])
        if not np.allclose(x, core_xyz[sources].mean(0), atol=1e-12, rtol=1e-12):
            raise ValueError("Candidate XYZ mismatch, recompute from first")
    if {tuple(w["right"]) for w in witnesses} != cuts:
        raise ValueError("Candidate source mismatch, recompute from first")
    if witnesses:
        graph = _adjacency(offsets[-1], _work_graph(scene, edges, banned, {}))
        for w in witnesses:
            keys = [tuple(o) for o in (*w["edge"], w["right"])]
            if not present.issuperset(keys):
                raise ValueError("Unknown merge witness, recompute from first")
            u, v, right = [offsets[i] + f for i, f in keys]
            if (
                owner[u] != owner[v]
                or owner[v] != owner[right]
                or v not in graph.indices[graph.indptr[u] : graph.indptr[u + 1]]
            ):
                raise ValueError("Invalid merge witness, recompute from first")


def _accept(check, track, cores, xyz, origin, cuts):
    """Split only the affected candidate. Each retry is a strict subset."""
    stats = check.stats
    source = _provenance(track, origin, cores)
    pending = [track]
    while pending:
        trial = pending.pop()
        ids = list(dict.fromkeys(origin[o] for o in trial if o in origin))
        if len(ids) == 1 and len(trial) == len(cores[ids[0]]):
            continue
        blocks = check.components(trial)
        if len(blocks) != 1 or len(blocks[0]) != len(trial):
            stats["bridge_rejections"] += 1
            for block in blocks:
                intact = {p for p in ids if block.issuperset(cores[p])}
                if not intact:
                    if block.isdisjoint(origin):
                        stats["orphan_cycles"] += 1
                    continue
                # Omit fragments of a broken original core. Recompute bridges
                # on the smaller graph, including after any geometry removal.
                pending.append(
                    [o for o in trial if o in block and origin.get(o, source.get(o)) in intact]
                )
            continue
        merged = len(ids) > 1
        extras = [o for o in trial if o not in origin]
        if merged:
            counts = defaultdict(int)
            for o in extras:
                counts[source[o]] += 1
            x = np.average(xyz[ids], axis=0, weights=[len(cores[i]) + counts[i] for i in ids])
        else:
            x = xyz[ids[0]]
        bad = check.invalid(trial if merged else extras, x, merged)
        if not bad and check.joint(trial) is not None:
            yield ids, trial, x
            continue
        stats["geometry_rejections"] += 1
        if bad and bad.isdisjoint(origin):
            pending.append([o for o in trial if o not in bad])
        elif merged:
            # Undo the last affecting concatenation, preserving earlier
            # submerges and their original per-observation weights.
            split = max(ids[1:], key=lambda p: cuts.get(cores[p][0], -1))
            pos = trial.index(cores[split][0])
            pending.extend((trial[:pos], trial[pos:]))
        elif len(extras) > 1:
            subset = _consensus(*check.rays(trial))
            if subset is not None:
                smaller = [trial[k] for k in subset]
                if set(smaller).issuperset(cores[ids[0]]):
                    pending.append(smaller)


def _retry_free(check, result, xyz, released, old_owner, origin):
    """One deterministic pass over competing points, with private growth.

    A failed trial never reserves features. Each point is visited at most once
    and each of its new feature IDs is visited at most once during its BFS.
    """
    graph, offsets, stats = check.graph, check.offsets, check.stats
    owner, _ = _owners(check.s, result, offsets)

    def neighbors(u):
        return graph.indices[graph.indptr[u] : graph.indptr[u + 1]]

    impacted = set()
    for i, f in released:
        impacted.update(owner[neighbors(offsets[i] + f)].tolist())
        impacted.add(old_owner[i, f])
    for p in sorted(impacted - {-1}):
        core = result[p]
        if not core:
            continue
        views = {i for i, _ in core}
        nodes = [int(offsets[i] + f) for i, f in core]
        seen = set(nodes)
        extra = []
        merged = len({origin[o] for o in core if o in origin}) > 1
        for u in nodes:
            for v in neighbors(u):
                if owner[v] >= 0 or v in seen:
                    continue
                seen.add(v)
                i = int(np.searchsorted(offsets, v, side="right") - 1)
                o = i, int(v - offsets[i])
                if (
                    i in views
                    or old_owner.get(o) == p
                    or check.invalid([o], xyz[p], False)
                    or (merged and check.invalid([o], xyz[p], True))
                ):
                    continue
                views.add(i)
                extra.append(o)
                nodes.append(v)
        if not extra:
            continue
        stats["retry_proposed"] += len(extra)
        trial = core + extra
        for block in check.components(trial):
            if block.issuperset(core) and len(block) > len(core):
                supported = [o for o in extra if o in block]
                if check.joint(core + supported) is None:
                    stats["geometry_rejections"] += 1
                    continue
                for i, f in supported:
                    owner[offsets[i] + f] = p
                result[p] = core + supported
                stats["retry_accepted"] += len(supported)
                break


def _retry_merges(check, result, xyz, proposals):
    """Revisit pairs blocked by provisional owners that were just released."""
    graph, offsets, stats = check.graph, check.offsets, check.stats
    owner, views = _owners(check.s, result, offsets)
    previous = {o: p for p, t in enumerate(proposals) for o in t}
    pairs = set()
    for p, t in enumerate(result):
        if not t or t == proposals[previous[t[0]]]:
            continue
        for i, f in t:
            u = offsets[i] + f
            for v in graph.indices[graph.indptr[u] : graph.indptr[u + 1]]:
                q = int(owner[v])
                if q >= 0 and q != p and previous[t[0]] != previous[result[q][0]]:
                    pairs.add((min(p, q), max(p, q)))
    # Each pair gets one chance. Track representatives follow earlier
    # commits, including when one of the original lists has been emptied.
    anchors = [offsets[t[0][0]] + t[0][1] if t else -1 for t in result]
    for left, right in sorted(pairs):
        a, b = sorted((int(owner[anchors[left]]), int(owner[anchors[right]])))
        if a == b or not views[a].isdisjoint(views[b]):
            continue
        stats["retry_merge_attempts"] += 1
        trial = result[a] + result[b]
        n, m = len(result[a]), len(result[b])
        x = (n * xyz[a] + m * xyz[b]) / (n + m)
        if check.invalid(trial, x, True):
            stats["geometry_rejections"] += 1
            continue
        blocks = check.components(trial)
        if len(blocks) != 1 or len(blocks[0]) != len(trial):
            stats["bridge_rejections"] += 1
            continue
        if check.joint(trial) is None:
            stats["geometry_rejections"] += 1
            continue
        for i, f in result[b]:
            owner[offsets[i] + f] = a
        views[a].update(views[b])
        result[a], result[b], xyz[a] = trial, [], x
        stats["retry_merges"] += 1


def close_new(
    scene, R, C, X, tracks, edges, banned, core_xyz, cores, *, proposal=None, policy="strict"
):
    """Commit a provisional snapshot against the immutable pre-proposal groups."""
    if policy not in ("strict", "legacy"):
        raise ValueError("Unknown association policy")
    offsets = _offsets(scene)
    _owners(scene, cores, offsets)
    _owners(scene, tracks, offsets)
    origin = {o: p for p, t in enumerate(cores) for o in t}
    present = {o for t in tracks for o in t}
    if not present.issuperset(origin) or not present.isdisjoint(banned):
        raise ValueError("Missing core observation or banned re-entry. Recompute from first")
    if len(core_xyz) != len(cores) or len(X) != len(tracks):
        raise ValueError("Inconsistent core/candidate XYZ. Recompute from first")
    # Relocation supplies its own additions and must never grow outside them.
    growth = proposal is not None
    proposal = proposal or {}
    stats = dict(
        policy=policy,
        estimated_peak_bytes=_graph_budget(scene, edges),
        bridge_rejections=0,
        orphan_cycles=0,
        retry_proposed=0,
        retry_accepted=0,
        retry_merges=0,
        retry_merge_attempts=0,
        geometry_rejections=proposal.get("merge_inconsistent", 0),
        retry_stop="no released observations" if growth else "local proposal only",
    )
    check = _AssociationCheck(scene, R, C, edges, banned, stats)
    if policy == "legacy":
        X, result, _ = _legacy_close(scene, X, tracks, edges, banned, set(origin))
    else:
        cuts = {tuple(w["right"]): i for i, w in enumerate(proposal.get("merge_witnesses", []))}
        result = list(cores)
        X = np.array(core_xyz, dtype=float, copy=True)
        released = {}
        for trial in tracks:
            p = origin.get(trial[0])
            if p is not None and trial == cores[p]:
                continue
            for ids, accepted, x in _accept(check, trial, cores, core_xyz, origin, cuts):
                p = min(ids)
                for q in ids:
                    result[q] = []
                result[p], X[p] = accepted, x
            if growth:
                released.update(_provenance(trial, origin, cores))
        if released:
            for t in result:
                for o in t:
                    released.pop(o, None)
            if released:
                _retry_free(check, result, X, released.keys(), released, origin)
                stats["retry_stop"] = "one pass over competing owners"
        if growth and (released or sum(bool(t) for t in result) > len(tracks)):
            _retry_merges(check, result, X, tracks)
            stats["retry_stop"] = "one pass over affected owners and merge pairs"
        X = X[[p for p, t in enumerate(result) if t]]
        result = [t for t in result if t]
    _owners(scene, result, offsets)
    committed = {o for t in result for o in t}
    if not committed.issuperset(origin) or not committed.isdisjoint(banned):
        raise ValueError("Association commit violated core coverage or ban")
    # Count unsupported associations in the legacy control using the same graph.
    unsupported_merges = unsupported_new = orphan_reentry = 0
    for t in result:
        ids = {origin[o] for o in t if o in origin}
        if len(ids) == 1 and len(t) == len(cores[next(iter(ids))]):
            continue
        blocks = check.components(t)
        supported = [b for b in blocks if any(b.issuperset(cores[p]) for p in ids)]
        orphan_reentry += sum(b.isdisjoint(origin) for b in blocks)
        unsupported_new += len(set(t).difference(origin, *supported))
        unsupported_merges += (
            len(ids) - 1 - sum(sum(b.issuperset(cores[p]) for p in ids) - 1 for b in supported)
        )
        if policy == "strict" and (len(supported) != 1 or len(supported[0]) != len(t)):
            raise ValueError("Unsupported association after closure")
    accepted = len(committed) - len(origin)
    proposed = len(present) - len(origin) + stats["retry_proposed"]
    merged = len(cores) - len(result)
    attempted = proposal.get("merge_attempts", len(cores) - len(tracks))
    attempted += stats["retry_merge_attempts"]
    stats.update(
        proposed=proposed,
        accepted=accepted,
        rolled_back=proposed - accepted,
        merge_attempts=attempted,
        merge_accepted=merged,
        merge_rolled_back=attempted - merged,
        merge_undone=len(result) - len(tracks) + stats["retry_merges"],
        unsupported_merges=unsupported_merges,
        unsupported_new=unsupported_new,
        orphan_reentry=orphan_reentry,
        core=len(origin),
        core_covered=len(committed.intersection(origin)),
        duplicate_owners=0,
        banned_reentry=len(committed.intersection(banned)),
        input_observations=len(present),
        observations=len(committed),
        tracks=len(result),
        new_on_cycles=accepted,
        pruned=len(present - committed),
        changed=bool(accepted or merged),
        net_changed=bool(accepted or merged),
    )
    return X, result, stats


def complete(scene, R, C, X, tracks, edges, banned, policy="strict"):
    proposed, trial, stats = complete_merge(scene, R, C, X, tracks, edges, banned)
    X, tracks, closure = close_new(
        scene, R, C, proposed, trial, edges, banned, X, tracks, proposal=stats, policy=policy
    )
    stats.update(
        closure=closure,
        observations=closure["observations"],
        tracks=len(tracks),
        added=closure["accepted"],
        merged=closure["merge_accepted"],
        changed=closure["net_changed"],
        net_changed=closure["net_changed"],
        provisional=False,
    )
    return X, tracks, stats


def final_associations(scene, R, C, X, tracks, edges, banned, cores):
    """Revalidate modified points after final pruning, using only survivors."""
    X, clean, _, stats = filter_points(scene, R, C, X, tracks, "final")
    origin = {o: p for p, t in enumerate(cores) for o in t}
    changed = set()
    for t in tracks:
        p = origin.get(t[0])
        if p is None or t != cores[p]:
            changed.update(t)
    audit = dict(checked=0, broken=0, refitted=0, rejected_geometry=0, no_core=0)
    stats["association_audit"] = audit
    if not changed:
        return X, clean, stats
    check = _AssociationCheck(scene, R, C, edges, banned, audit)
    result, xyz = [], []
    for t, x in zip(clean, X):
        if t[0] not in changed:
            result.append(t)
            xyz.append(x)
            continue
        audit["checked"] += 1
        blocks = check.components(t)
        if len(blocks) == 1 and len(blocks[0]) == len(t) and not blocks[0].isdisjoint(origin):
            result.append(t)
            xyz.append(x)
            continue
        audit["broken"] += 1
        # Refit every surviving supported part in the *final* camera frame.
        # A failed fit is dropped, never replaced by stale first-pass XYZ.
        pending = [t]
        while pending:
            part = pending.pop()
            for block in check.components(part):
                if block.isdisjoint(origin):
                    audit["no_core"] += 1
                    continue
                group = [o for o in part if o in block]
                fit = check.joint(group)
                if fit is not None:
                    _, kept, _, _ = filter_points(scene, R, C, fit[None], [group], "final")
                    if kept:
                        if len(kept[0]) < len(group):
                            pending.append(kept[0])
                        else:
                            result.append(group)
                            xyz.append(fit)
                            audit["refitted"] += 1
                        continue
                audit["rejected_geometry"] += 1
    _owners(scene, result, check.offsets)
    if any(o in banned for t in result for o in t):
        raise ValueError("Banned observation in final model")
    total = sum(map(len, result))
    audit["rejected_observations"] = stats["observations"] - total
    stats.update(
        tracks=len(result), observations=total, changed=stats["changed"] or bool(audit["broken"])
    )
    return np.asarray(xyz).reshape(-1, 3), result, stats

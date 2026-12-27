"""Candidate image-pair generation for feature matching."""
import numpy as np


MAX_PAIRS_PER_IMAGE = 39


def _pair_limit(max_pairs_per_image):
    if max_pairs_per_image is None:
        max_pairs_per_image = MAX_PAIRS_PER_IMAGE
    if (isinstance(max_pairs_per_image, (bool, np.bool_)) or
            not isinstance(max_pairs_per_image, (int, np.integer)) or
            not 1 <= max_pairs_per_image <= MAX_PAIRS_PER_IMAGE):
        raise ValueError(f"max_pairs_per_image must be in [1, {MAX_PAIRS_PER_IMAGE}]")
    return int(max_pairs_per_image)


def _as_depth_array(depth, name):
    """Normalize VGGT depth/confidence arrays to (N, H, W)."""
    value = np.asarray(depth)
    while value.ndim > 3 and value.shape[0] == 1:
        value = value[0]
    if value.ndim == 4 and value.shape[-1] == 1:
        value = value[..., 0]
    if value.ndim != 3:
        raise ValueError(f"{name} must have shape (N, H, W), got {value.shape}")
    return value


def _bilinear_sample_targets(images, uv):
    """Sample N target images for batches of projected point sets."""
    n, h, w = images.shape
    if uv.ndim != 4 or uv.shape[1] != n or uv.shape[3] != 2:
        raise ValueError(f"uv must have shape (B, {n}, S, 2), got {uv.shape}")

    u = uv[:, :, :, 0]
    v = uv[:, :, :, 1]
    inside = (np.isfinite(u) & np.isfinite(v) &
              (u >= 0.0) & (u <= w - 1.0) &
              (v >= 0.0) & (v <= h - 1.0))
    safe_u = np.nan_to_num(u, nan=0.0, posinf=w - 1.0, neginf=0.0)
    safe_v = np.nan_to_num(v, nan=0.0, posinf=h - 1.0, neginf=0.0)
    safe_u = np.clip(safe_u, 0.0, w - 1.0)
    safe_v = np.clip(safe_v, 0.0, h - 1.0)
    u0 = np.floor(safe_u).astype(np.int64)
    v0 = np.floor(safe_v).astype(np.int64)
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    du = safe_u - u0
    dv = safe_v - v0

    image_idx = np.arange(n, dtype=np.int64)[None, :, None]
    q00 = images[image_idx, v0, u0].astype(np.float64, copy=False)
    q10 = images[image_idx, v0, u1].astype(np.float64, copy=False)
    q01 = images[image_idx, v1, u0].astype(np.float64, copy=False)
    q11 = images[image_idx, v1, u1].astype(np.float64, copy=False)
    valid = inside & (np.isfinite(q00) & np.isfinite(q10) &
                      np.isfinite(q01) & np.isfinite(q11))
    # Difference form preserves a constant field exactly. In particular, an
    # all-ones confidence map must not reject pixels at threshold 1.
    top = q00 + du * (q10 - q00)
    bottom = q01 + du * (q11 - q01)
    return top + dv * (bottom - top), valid


def _median_parallax(points, centers, start, valid):
    """Median acute triangulation angle of depth-consistent samples, in degrees."""
    i, j, k = np.nonzero(valid)
    angles = np.zeros(valid.shape[:2])
    if not len(i):
        return angles
    a = points[i, k] - centers[i + start]
    b = points[i, k] - centers[j]
    cross = np.linalg.norm(np.cross(a, b), axis=1)
    dot = np.abs(np.einsum('ij,ij->i', a, b))
    samples = np.full(valid.shape, np.nan)
    samples[i, j, k] = np.degrees(np.arctan2(cross, dot))
    observed = valid.any(axis=2)
    angles[observed] = np.nanmedian(samples[observed], axis=1)
    return angles


def _select_graph(quality, eligible, centers, axes, support, cap, connect):
    """Build a degree-bounded spanning forest, then diversify both endpoints.

    Matrices are symmetric. All edges, including bridges, go through add().
    For cap >= 2 every tree has a free endpoint. When requested, the last
    bridge pass can therefore connect even disjoint visibility components.
    """
    n = len(centers)
    neighbors = np.zeros((n, n), dtype=bool)
    degree = np.zeros(n, dtype=int)
    parent = list(range(n))
    delta = centers[None, :, :] - centers[:, None, :]
    dist = np.linalg.norm(delta, axis=2)
    directions = np.divide(delta, dist[..., None], out=np.zeros_like(delta),
                           where=dist[..., None] > 0)
    axis_cos = np.clip(axes @ axes.T, -1., 1.)
    novelty = np.ones((n, n))
    bridges = 0
    components = n

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def add(i, j):
        nonlocal components
        if degree[i] >= cap or degree[j] >= cap or neighbors[i, j] or i == j:
            return False
        a, b = root(i), root(j)
        if a != b:
            parent[b] = a
            components -= 1
        for src, dst in ((i, j), (j, i)):
            neighbors[src, dst] = True
            degree[src] += 1
            # Similar baseline bearings AND target optical axes indicate
            # a redundant view. An opposite bearing gives full novelty.
            bearing = np.clip(directions[src] @ directions[src, dst], 0., 1.)
            similarity = bearing * np.maximum(axis_cos[dst], 0.)
            novelty[src] = np.minimum(novelty[src], 1. - similarity ** 8)
        return True

    def span(mask, weights, fallback=False):
        nonlocal bridges
        i, j = np.nonzero(np.triu(mask, 1))
        for k in np.argsort(-weights[i, j], kind='stable'):
            if components <= 1:
                break
            a, b = i[k], j[k]
            if root(a) != root(b) and add(a, b) and fallback:
                bridges += 1

    span(eligible, quality)
    if connect and components > 1:
        # Prefer bridges with actual overlap, even if below the main
        # thresholds. Only when none work, try nearby, similarly oriented
        # cameras. These are matching proposals, never geometry constraints.
        span((support > 0) & ~eligible, quality + 0.1 * support, fallback=True)
        if components > 1:
            positive = dist[dist > 0]
            scale = np.median(positive) if positive.size else 1.
            span(~neighbors, (1. + axis_cos) / (1. + dist / scale), fallback=True)

    # Give low-degree frames first choice in each round. The same pair
    # consumes a slot at each end, including when a neighbor chose us.
    while True:
        added = False
        for i in np.argsort(degree, kind='stable'):
            if degree[i] >= cap:
                continue
            js = np.flatnonzero(eligible[i] & ~neighbors[i] & (degree < cap))
            if not len(js):
                continue
            diversity = (novelty[i, js] + novelty[js, i]) * .5
            scores = quality[i, js] * (.5 + .5 * diversity)
            added |= add(i, js[np.argmax(scores)])
        if not added:
            break
    pairs = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(neighbors, 1)))]
    return pairs, bridges, components, int(degree.max(initial=0))


def select_covisibility_pairs(
    image_names,
    extrinsics,
    intrinsics,
    depth,
    depth_conf=None,
    grid_size=16,
    visibility_threshold=0.10,
    min_visible_points=8,
    depth_rel_tol=0.10,
    depth_abs_tol=0.05,
    conf_percentile=60.0,
    conf_threshold=None,
    max_pairs_per_image=MAX_PAIRS_PER_IMAGE,
    source_batch_size=16,
    air_ground_adaptive=True,
    same_type_visibility_threshold=0.20,
    cross_type_visibility_threshold=0.05,
    same_type_min_visible_points=8,
    cross_type_min_visible_points=3,
    ensure_nonisolated=True,
    min_parallax_deg=1.5,
    min_baseline_ratio=0.02,
    radial=None,
):
    """Select image pairs using VGGT depth reprojection consistency.

    ``extrinsics`` are assumed to be world-to-camera matrices ``[R|t]``:
    ``X_cam = R @ X_world + t``. Intrinsics must use the same resolution as
    the depth maps. Each image contributes a uniform ``grid_size x grid_size``
    set of source pixels. A directed visibility rate is computed by projecting
    those points into every other image and checking positive depth, image
    bounds, target confidence, and target-depth consistency.

    Mixed air-ground datasets are detected from the ``Terr_`` filename prefix.
    By default, same-type pairs use stricter covisibility while air-ground pairs
    use looser thresholds. Strong edges need overlap, normalized baseline
    and triangulation angle. With ensure_nonisolated, weaker edges are used
    only to connect components. A cap of 1 can only form a matching.
    max_pairs_per_image may lower the hard maximum of 39, including bridges.
    """
    names = list(image_names)
    ext = np.asarray(extrinsics, dtype=np.float64)
    K = np.asarray(intrinsics, dtype=np.float64)
    dep = _as_depth_array(depth, "depth")
    conf = None if depth_conf is None else _as_depth_array(depth_conf, "depth_conf")

    n = len(names)
    max_pairs_per_image = _pair_limit(max_pairs_per_image)
    if not (0 <= min_parallax_deg <= 90 and 0 <= min_baseline_ratio < np.inf):
        raise ValueError("invalid minimum parallax or normalized baseline")
    if ext.shape != (n, 3, 4):
        raise ValueError(f"extrinsics must have shape ({n}, 3, 4), got {ext.shape}")
    if K.shape != (n, 3, 3):
        raise ValueError(f"intrinsics must have shape ({n}, 3, 3), got {K.shape}")
    if dep.shape[0] != n:
        raise ValueError(f"depth image count mismatch: {dep.shape[0]} vs {n}")
    if conf is not None and conf.shape != dep.shape:
        raise ValueError(f"depth_conf shape mismatch: {conf.shape} vs {dep.shape}")
    if grid_size < 1 or min_visible_points < 1 or source_batch_size < 1:
        raise ValueError(
            "grid_size, min_visible_points, and source_batch_size must be positive"
        )

    if not np.isfinite(ext).all() or not np.isfinite(K).all():
        raise ValueError("Camera matrices must be finite")
    if n < 2:
        return []
    _, h, w = dep.shape
    ground_mask = np.array(
        [name.startswith("Terr_") for name in names], dtype=bool
    )
    mixed_air_ground = bool(ground_mask.any() and (~ground_mask).any())
    use_adaptive = air_ground_adaptive and mixed_air_ground
    if use_adaptive:
        category_min_points = (
            same_type_min_visible_points,
            cross_type_min_visible_points,
        )
    else:
        category_min_points = (min_visible_points,)
    if any(value < 1 for value in category_min_points):
        raise ValueError("category min-visible-point values must be positive")
    if any(value > grid_size * grid_size for value in category_min_points):
        raise ValueError("min-visible-point values cannot exceed grid_size**2")
    projection_min_points = min(category_min_points)

    # Sample cell centers so the samples cover the complete image area.
    us = (np.arange(grid_size, dtype=np.float64) + 0.5) * w / grid_size
    vs = (np.arange(grid_size, dtype=np.float64) + 0.5) * h / grid_size
    uu, vv = np.meshgrid(us, vs)
    sample_uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
    sample_x = np.clip(np.rint(sample_uv[:, 0]).astype(np.int64), 0, w - 1)
    sample_y = np.clip(np.rint(sample_uv[:, 1]).astype(np.int64), 0, h - 1)

    K_inv = np.linalg.inv(K)
    source_points = []
    ranges = np.zeros(n)
    source_valid_counts = np.zeros(n, dtype=np.int64)
    conf_thresholds = np.full(n, -np.inf, dtype=np.float64)

    for i in range(n):
        d = dep[i, sample_y, sample_x]
        valid = np.isfinite(d) & (d > 0.0)
        if conf is not None:
            c = conf[i, sample_y, sample_x]
            c_valid = np.isfinite(c)
            if conf_threshold is None:
                if c_valid.any():
                    conf_thresholds[i] = np.percentile(c[c_valid], conf_percentile)
            else:
                conf_thresholds[i] = conf_threshold
            valid &= c_valid & (c >= conf_thresholds[i])

        source_valid_counts[i] = int(valid.sum())
        if source_valid_counts[i] == 0:
            source_points.append(np.empty((0, 3), dtype=np.float64))
            continue

        uv1 = np.concatenate(
            [sample_uv[valid], np.ones((source_valid_counts[i], 1), dtype=np.float64)],
            axis=1,
        )
        X_cam = (K_inv[i] @ uv1.T).T * d[valid, None]
        if radial is not None and radial[i]:
            from utils.global_v2.scene import undistort
            ray = undistort(K[i], radial[i], sample_uv[valid])
            X_cam = ray * (d[valid, None] / ray[:, 2:])
        ranges[i] = np.median(np.linalg.norm(X_cam, axis=1))
        R = ext[i, :, :3]
        t = ext[i, :, 3]
        source_points.append((R.T @ (X_cam - t).T).T)

    max_source_points = int(source_valid_counts.max(initial=0))
    padded_points = np.zeros((n, max_source_points, 3), dtype=np.float64)
    padded_valid = np.zeros((n, max_source_points), dtype=bool)
    for i, points in enumerate(source_points):
        count = len(points)
        padded_points[i, :count] = points
        padded_valid[i, :count] = True

    directed = np.zeros((n, n), dtype=np.float64)
    visible_counts = np.zeros((n, n), dtype=np.int64)
    rotations = ext[:, :, :3]
    translations = ext[:, :, 3]
    centers = -np.einsum("nji,nj->ni", rotations, translations)
    parallax = np.zeros((n, n))
    target_enabled = source_valid_counts > 0
    for start in range(0, n, source_batch_size):
        stop = min(start + source_batch_size, n)
        source_indices = np.arange(start, stop)
        source_enabled = source_valid_counts[source_indices] >= projection_min_points
        if not source_enabled.any():
            continue
        X_world = padded_points[start:stop]

        # Project a batch of source point sets into every target camera.
        X_target = np.einsum(
            'nij,bsj->bnsi', rotations, X_world, optimize=True
        ) + translations[None, :, None, :]
        z = X_target[:, :, :, 2]
        valid = np.isfinite(z) & (z > 1e-6)
        valid &= padded_valid[start:stop, None, :]
        valid &= source_enabled[:, None, None]

        projected = np.einsum('nij,bnsj->bnsi', K, X_target, optimize=True)
        denominator = projected[:, :, :, 2]
        uv = np.full(projected[:, :, :, :2].shape, np.nan, dtype=np.float64)
        np.divide(
            projected[:, :, :, :2],
            denominator[:, :, :, None],
            out=uv,
            where=np.isfinite(denominator[:, :, :, None]) &
                  (np.abs(denominator[:, :, :, None]) > 1e-12),
        )
        if radial is not None and np.any(radial):
            for j in np.flatnonzero(radial):
                offset = uv[:, j] - K[j, :2, 2]
                r2 = np.sum((offset / K[j, [0, 1], [0, 1]])**2, axis=-1)
                uv[:, j] += offset * (radial[j]*r2)[..., None]
        valid &= (uv[:, :, :, 0] >= 0.0) & (uv[:, :, :, 0] <= w - 1.0)
        valid &= (uv[:, :, :, 1] >= 0.0) & (uv[:, :, :, 1] <= h - 1.0)
        valid &= target_enabled[None, :, None]
        valid[np.arange(stop - start), source_indices, :] = False

        target_depth, depth_ok = _bilinear_sample_targets(dep, uv)
        valid &= depth_ok & np.isfinite(target_depth) & (target_depth > 0.0)
        if conf is not None:
            target_conf, conf_ok = _bilinear_sample_targets(conf, uv)
            valid &= conf_ok & (target_conf >= conf_thresholds[None, :, None])

        depth_error = np.abs(z - target_depth)
        valid &= depth_error <= np.maximum(
            depth_abs_tol, depth_rel_tol * np.maximum(z, target_depth)
        )
        parallax[start:stop] = _median_parallax(X_world, centers, start, valid)
        counts = valid.sum(axis=2)
        visible_counts[start:stop, :] = counts
        directed[start:stop, :] = np.divide(
            counts,
            source_valid_counts[start:stop, None],
            out=np.zeros_like(counts, dtype=np.float64),
            where=source_valid_counts[start:stop, None] > 0,
        )

    same_type = ground_mask[:, None] == ground_mask[None, :]
    if use_adaptive:
        threshold = np.where(same_type, same_type_visibility_threshold,
                             cross_type_visibility_threshold)
        minimum = np.where(same_type, same_type_min_visible_points,
                           cross_type_min_visible_points)
    else:
        threshold, minimum = visibility_threshold, min_visible_points

    overlap = np.minimum(directed, directed.T)
    visible = np.minimum(visible_counts, visible_counts.T)
    angle = np.minimum(parallax, parallax.T)
    baseline = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    # Normalize by scene range so that arbitrary monocular scale cancels.
    typical_range = (ranges[:, None] + ranges[None, :]) * .5
    ratio = np.divide(baseline, typical_range, out=np.zeros_like(baseline),
                      where=typical_range > 0)
    eligible = ((overlap >= threshold) & (visible >= minimum) &
                (angle >= min_parallax_deg) & (ratio >= min_baseline_ratio))

    # Prefer moderate parallax. Long baselines eventually lose appearance
    # consistency, and near-coincident views give very little depth leverage.
    angle_weight = np.minimum(angle / 6., 1.) * (30. / np.maximum(30., angle))
    baseline_weight = np.minimum(ratio / .1, 1.)
    quality = np.sqrt(overlap) * angle_weight * (.5 + .5 * baseline_weight)
    support = (directed + directed.T) * .5
    pairs, bridges, components, max_degree = _select_graph(
        quality, eligible, centers, rotations[:, 2], support,
        max_pairs_per_image, ensure_nonisolated)
    print(f"Pairs: {len(pairs)} (geometry, grid={grid_size}x{grid_size}, "
          f"min_angle={min_parallax_deg:g}, min_baseline_ratio={min_baseline_ratio:g}, "
          f"eligible={np.count_nonzero(np.triu(eligible, 1))}, bridges={bridges}, "
          f"components={components}, max_degree={max_degree}, cap={max_pairs_per_image})")
    return pairs


def _generate_legacy_pairs(image_names, extrinsics, mode):
    """Preserve the previous exhaustive and distance-based pair policies."""
    n = len(image_names)
    if mode == 'exhaustive':
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        return pairs

    if mode not in ('rules', 'distance', 'auto'):
        raise ValueError(f"Unknown pair-generation mode: {mode}")

    is_ground = [name.startswith('Terr_') for name in image_names]
    has_ground = any(is_ground)
    centers = -np.einsum(
        'aij,aj->ai',
        extrinsics[:, :3, :3].transpose(0, 2, 1),
        extrinsics[:, :3, 3],
    )

    if has_ground:
        air_idx = [i for i in range(n) if not is_ground[i]]
        gnd_idx = [i for i in range(n) if is_ground[i]]
        pairs = []
        for i in gnd_idx:
            for j in range(i + 1, min(i + 21, n)):
                if is_ground[j]:
                    pairs.append((i, j))
        for ai in air_idx:
            for aj_idx in np.argsort(np.linalg.norm(centers[air_idx] - centers[ai], axis=1))[1:16]:
                aj = air_idx[aj_idx]
                if ai < aj:
                    pairs.append((ai, aj))
        for ai in air_idx:
            dists = np.linalg.norm(centers[gnd_idx] - centers[ai], axis=1)
            pairs.extend((ai, gnd_idx[k]) for k in np.argsort(dists)[:10])
        for gi in gnd_idx:
            dists = np.linalg.norm(centers[air_idx] - centers[gi], axis=1)
            pairs.extend((air_idx[k], gi) for k in np.argsort(dists)[:10])
        pairs = list(set(pairs))
        return pairs

    pairs = []
    for i in range(n):
        for j in np.argsort(np.linalg.norm(centers - centers[i], axis=1))[1:51]:
            if i < j:
                pairs.append((i, j))
    pairs = list(set(pairs))
    return pairs


def generate_pairs(
    image_names,
    extrinsics,
    mode='covisibility',
    intrinsics=None,
    depth=None,
    depth_conf=None,
    **covisibility_kwargs,
):
    """Generate candidate matching pairs.

    The default is VGGT depth-based covisibility. Legacy policies remain
    available with ``mode='exhaustive'`` or ``mode='rules'``/``'distance'``.
    ``mode='auto'`` is retained as a legacy alias for the distance policy.
    """
    if mode in ('covisibility', 'visibility'):
        if intrinsics is None or depth is None:
            raise ValueError(
                "covisibility pair generation requires intrinsics and depth; "
                "pass mode='rules' to use the legacy distance policy"
            )
        return select_covisibility_pairs(
            image_names,
            extrinsics,
            intrinsics,
            depth,
            depth_conf=depth_conf,
            **covisibility_kwargs,
        )
    # Explicit legacy modes provide a candidate pool without depth. Preserve
    # its order when possible and never introduce an edge outside that pool.
    cap = _pair_limit(covisibility_kwargs.get('max_pairs_per_image'))
    ext = np.asarray(extrinsics, dtype=np.float64)
    pairs = _generate_legacy_pairs(image_names, ext, mode)
    if pairs and np.bincount(np.asarray(pairs).ravel()).max() > cap:
        n = len(image_names)
        mask = np.zeros((n, n), dtype=bool)
        i, j = np.asarray(pairs).T
        mask[i, j] = mask[j, i] = True
        centers = -np.einsum('nji,nj->ni', ext[:, :3, :3], ext[:, :3, 3])
        distance = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        pairs, _, _, _ = _select_graph(1. / (1. + distance), mask, centers,
                                       ext[:, 2, :3], None, cap, connect=False)
    print(f"Pairs: {len(pairs)} ({mode} candidates, cap={cap})")
    return pairs

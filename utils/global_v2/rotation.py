"""Calibrated two-view estimation and robust, center-preserving rotation averaging.

The measurement list is JSON data. Its masks are packed in raw match row order
(big-endian bits in base64). Source "fallback" never produces feature edges.
All rotations map world to camera or body, and pair transforms map i to j.
"""

import base64
import time

import numpy as np
import pycolmap
import scipy
from scipy.sparse import bsr_matrix, coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized, lsmr
from scipy.spatial.transform import Rotation


def _pack(mask):
    return base64.b64encode(np.packbits(mask)).decode("ascii")


def _unpack(row):
    n = row["matches"]
    data = base64.b64decode(row["inlier_mask"], validate=True)
    if len(data) != (n + 7) // 8:
        raise ValueError("Incorrect length for essential inlier mask")
    mask = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=n).astype(bool)
    if int(mask.sum()) != row["verified"]:
        raise ValueError("Inconsistent essential inlier count")
    return mask


def _canonical(matches):
    result = {}
    for (a, b), rows in matches.items():
        rows = np.asarray(rows)
        if rows.ndim != 2 or rows.shape[1] != 3:
            raise ValueError("Expected (feature_i, feature_j, score) per match")
        if a > b:
            a, b = b, a
            rows = rows[:, [1, 0, 2]]
        if a == b or (a, b) in result:
            raise ValueError("Duplicate pair or self-pair in matching graph")
        result[(int(a), int(b))] = rows
    return result


def verified_edges(matches, measurements):
    """Recover only usable calibrated inliers from the same raw match cache."""
    pairs = _canonical(matches)
    edges = {}
    for row in measurements:
        pair = row["i"], row["j"]
        if pair not in pairs or len(pairs[pair]) != row["matches"]:
            raise ValueError("Measurement does not correspond to raw pair")
        points = pairs.pop(pair)
        mask = _unpack(row)
        if row["source"] == "visual":
            edges[pair] = points[mask]
        elif row["source"] != "fallback":
            raise ValueError("Unknown rotation measurement source")
    if pairs:
        raise ValueError("Missing measurements for raw pairs")
    return edges


def _triangulate(bi, bj, R, t):
    """Midpoint of the closest points on the two calibrated viewing lines.

    Work in camera j. Keep negative-depth solutions until the separate
    cheirality check so that its denominator includes all successful fits.
    """
    a = bi @ R.T
    cosine = np.einsum("ij,ij->i", a, bj)
    det = 1 - cosine**2
    good = det > 1e-12
    safe = np.where(good, det, 1.0)
    v, w = a @ t, bj @ t
    si = (cosine * w - v) / safe
    sj = (w - cosine * v) / safe
    points = (a * si[:, None] + t + bj * sj[:, None]) * 0.5
    good &= np.isfinite(points).all(axis=1)
    positive = good & (points[:, 2] > 0) & ((points - t) @ R[:, 2] > 0)
    parallax = np.degrees(np.arctan2(np.sqrt(np.maximum(0.0, det)), cosine))
    return points, good, positive, parallax


def _quality(bi, bj, R, t, initial, homography):
    """Re-score the *whole* pair on unit bearings, independently of E-RANSAC."""
    n = len(bi)
    normal = np.cross(t, bi @ R.T)
    norm = np.linalg.norm(normal, axis=1)
    valid = norm > 1e-12
    angles = np.full(n, np.inf)
    dots = np.abs(np.einsum("ij,ij->i", bj, normal))
    angles[valid] = np.degrees(np.arcsin(np.clip(dots[valid] / norm[valid], 0.0, 1.0)))
    median = float(np.median(angles[valid])) if valid.any() else None
    angular = angles <= 2.0
    count = int(angular.sum())
    xyz, ok, positive, parallax = _triangulate(bi, bj, R, t)
    n_ok = int(ok.sum())
    n_positive = int(positive.sum())
    keep = angular & positive
    angle = float(np.median(parallax[keep])) if keep.any() else 0.0
    diff = float(np.degrees(Rotation.from_matrix(R @ initial.T).magnitude()))
    conflict = diff > 8.0
    ratio = None
    if keep.sum() >= 4:
        pts = xyz[keep]
        sv = np.linalg.svd(pts - pts.mean(axis=0), compute_uv=False)
        if sv[0] > 1e-12:
            ratio = float(sv[-1] / sv[0])
    n_h = homography() if conflict and count else None
    planar = (ratio is not None and ratio < 0.05) or (n_h is not None and n_h >= 0.8 * count)
    fail = []
    if count < 15 or count < 0.2 * n:
        fail.append("angular_support")
    if median is None or median > 5.0:
        fail.append("angular_median")
    if n_ok < 0.3 * n:
        fail.append("triangulation")
    if not n_ok or n_positive < 0.3 * n_ok:
        fail.append("cheirality")
    weight = max(1, count) * float(np.clip(angle / 15.0, 0.2, 1.0))
    weight *= (0.5 if conflict else 1.0) * (0.3 if planar else 1.0)
    return dict(
        angular_valid=int(valid.sum()),
        angular_inliers=count,
        angular_fraction=count / n,
        median_epipolar_deg=median,
        triangulated=n_ok,
        triangulated_fraction=n_ok / n,
        positive_depth=n_positive,
        positive_fraction=n_positive / max(1, n_ok),
        median_parallax_deg=angle,
        prediction_gap_deg=diff,
        conflict=conflict,
        planar=planar,
        singular_ratio=ratio,
        homography_inliers=n_h,
        visual_weight=weight,
        rejection=fail,
    )


def _fit(scene, i, j, raw, prior, unit_camera, error_px):
    n = len(raw)
    row = dict(
        i=i,
        j=j,
        matches=n,
        verified=0,
        R_ji=None,
        t_ji=None,
        source="fallback",
        R_ra=prior.tolist(),
        weight=15.0,
        rejection=["too_few_for_E"],
        inlier_mask=_pack(np.zeros(n, bool)),
    )
    if n < 5:
        return row
    bearings = []
    for k, view in enumerate((i, j)):
        keys = raw[:, k].astype(np.int64)
        if np.any(raw[:, k] != keys) or keys.min() < 0 or keys.max() >= len(scene.kp[view]):
            raise ValueError(f"Invalid feature ID at view {view}")
        b = np.asarray(scene.rays(view, scene.kp[view][keys]), np.float64)
        if not np.isfinite(b).all() or np.any(b[:, 2] <= 0):
            raise ValueError(f"Invalid calibrated bearing at view {view}")
        bearings.append(b / np.linalg.norm(b, axis=1, keepdims=True))
    bi, bj = bearings
    x, y = bi[:, :2] / bi[:, 2:], bj[:, :2] / bj[:, 2:]
    if any(np.linalg.matrix_rank(u - u.mean(axis=0)) < 2 for u in (x, y)):
        row["rejection"] = ["collinear_pixels"]
        return row
    # The common camera is the normalized image plane of the two calibrated
    # models. This also supports two different focal lengths and distortion.
    f = [float(np.mean([scene.K[v, 0, 0], scene.K[v, 1, 1]])) for v in (i, j)]
    threshold = 0.5 * error_px * (1.0 / f[0] + 1.0 / f[1])
    opts = pycolmap.RANSACOptions(
        max_error=threshold,
        confidence=0.999,
        min_inlier_ratio=0.1,
        min_num_trials=32,
        max_num_trials=10000,
        random_seed=42,
        num_threads=1,
    )
    try:
        fit = pycolmap.estimate_essential_matrix(x, y, unit_camera, unit_camera, opts)
    except (ValueError, RuntimeError) as exc:
        row["rejection"] = ["essential", str(exc)]
        return row
    if fit is None:
        row["rejection"] = ["essential"]
        return row
    mask = np.asarray(fit["inlier_mask"], bool).reshape(-1)
    if len(mask) != n:
        raise RuntimeError("PyCOLMAP returned mismatched inlier mask")
    row.update(verified=int(mask.sum()), inlier_mask=_pack(mask))
    # estimate_essential_matrix already chooses the pose by cheirality.
    pose = fit["cam2_from_cam1"]
    R, t = pose.rotation.matrix(), np.asarray(pose.translation, np.float64)
    if (
        not np.isfinite(R).all()
        or not np.isfinite(t).all()
        or np.linalg.norm(t) < 1e-12
        or mask.sum() < 5
    ):
        row["rejection"] = ["invalid_pose"]
        return row
    t = t / np.linalg.norm(t)

    def homography_count():
        try:
            fit_h = pycolmap.estimate_homography_matrix(x, y, opts)
        except (RuntimeError, ValueError):
            return None
        return int(fit_h["num_inliers"]) if fit_h else None

    row.update(R_ji=R.tolist(), t_ji=t.tolist(), threshold_normalized=threshold)
    row.update(_quality(bi, bj, R, t, prior, homography_count))
    if not row["rejection"]:
        row.update(source="visual", R_ra=row["R_ji"], weight=row["visual_weight"])
    return row


def verify(scene, R, C, matches, *, error_px=2.0):
    """Use all candidate pairs, including zero-match pairs, without depth gating."""
    started = time.perf_counter()
    rotations, _ = scene.camera_poses(R, C)
    if not np.isfinite(rotations).all() or not np.isfinite(C).all():
        raise ValueError("Nonfinite initial pose for rotation averaging")
    if not np.isfinite(error_px) or error_px <= 0:
        raise ValueError("Essential verification requires a positive threshold")
    unit = pycolmap.Camera(model="PINHOLE", params=np.array([1.0, 1.0, 0.0, 0.0]))
    rows = []
    raw = _canonical(matches)
    for (i, j), points in sorted(raw.items()):
        if i < 0 or j >= len(rotations):
            raise ValueError(f"Invalid view pair {(i, j)}")
        prior = rotations[j] @ rotations[i].T
        rows.append(_fit(scene, i, j, points, prior, unit, error_px))
    edges = verified_edges(raw, rows)
    stats = dict(
        solver="pycolmap.estimate_essential_matrix",
        version=pycolmap.__version__,
        error_px=error_px,
        seed=42,
        pairs=len(rows),
        raw_matches=sum(row["matches"] for row in rows),
        geometric_inliers=sum(row["verified"] for row in rows),
        usable_inliers=sum(map(len, edges.values())),
        visual=len(edges),
        fallback=len(rows) - len(edges),
        planar=sum(bool(r.get("planar")) for r in rows),
        conflicts=sum(bool(r.get("conflict")) for r in rows),
        zero_match=sum(r["matches"] == 0 for r in rows),
        elapsed_s=time.perf_counter() - started,
    )
    return edges, rows, stats


def _residual(R, i, j, M):
    """Log(M^T R_j R_i^T) in camera i."""
    return Rotation.from_matrix(M.transpose(0, 2, 1) @ R[j] @ R[i].transpose(0, 2, 1)).as_rotvec()


def _jacobian_blocks(Ri, error):
    """Return the j block, the i block is its negative.

    With R' = R Exp(delta), the argument of Log is right-perturbed by
    R_i (delta_j - delta_i) to first order. Apply the inverse right Jacobian.
    """
    x, y, z = error.T
    h = np.zeros_like(Ri)
    h[:, 0, 1], h[:, 1, 0] = -z, z
    h[:, 0, 2], h[:, 2, 0] = y, -y
    h[:, 1, 2], h[:, 2, 1] = -x, x
    theta = np.linalg.norm(error, axis=1)
    beta = 1.0 / 12.0 + theta**2 / 720.0
    use = theta > 1e-4
    half = 0.5 * theta[use]
    beta[use] = (1.0 - half / np.tan(half)) / theta[use] ** 2
    return (np.eye(3) + 0.5 * h + beta[:, None, None] * (h @ h)) @ Ri


def _linearization(R, i, j, error):
    J = _jacobian_blocks(R[i], error)
    blocks = np.stack((-J, J), axis=1).reshape(-1, 3, 3)
    cols = np.column_stack((i, j)).ravel()
    ptr = np.arange(0, len(cols) + 1, 2)
    full = bsr_matrix((blocks, cols, ptr), shape=(3 * len(i), 3 * len(R)))
    return full.tocsr()[:, 3:]  # Local node 0 is fixed, not softly constrained.


def _least_squares(A):
    """Reuse the sparse factorization during L1 ADMM, bound fill for large graphs."""
    if A.shape[1] > 3000:

        def iterative(b):
            solution, status, *_ = lsmr(A, b, atol=1e-9, btol=1e-9)
            if status not in (0, 1, 2, 4, 5):
                raise RuntimeError(f"Rotation LSMR failed with status {status}")
            return solution

        return iterative
    transposed = A.T.tocsr()
    solve = factorized((transposed @ A).tocsc())
    return lambda b: solve(transposed @ b)


def _l1_step(J, error, weight):
    """Solve min sum_e w_e ||e_e + J_e dx||_2 by weighted split ADMM."""
    scale = np.sqrt(weight)[:, None]
    weighted = J.multiply(np.repeat(scale, 3, axis=0)).tocsr()
    solve = _least_squares(weighted)
    z, dual = error.copy(), np.zeros_like(error)
    inv_rho = np.deg2rad(1.0)
    for _ in range(80):
        step = solve(((z - error - dual) * scale).ravel())
        linear = error + (J @ step).reshape(-1, 3)
        arg = linear + dual
        norm = np.linalg.norm(arg, axis=1, keepdims=True)
        old_z = z
        z = arg * np.maximum(0.0, 1.0 - inv_rho / np.maximum(1e-15, norm))
        dual += linear - z
        if max(np.max(np.abs(linear - z)), np.max(np.abs(z - old_z))) < 1e-8:
            break
    return step


_SIGMA2 = np.deg2rad(5.0) ** 2


def _irls_weights(squared_norm, weight):
    return weight * _SIGMA2 / (squared_norm + _SIGMA2) ** 2


def _optimize(R, i, j, M, weight, l1):
    """One robust SO(3) optimization with a single block weight for each edge."""

    def cost(e):
        s = np.sum(e**2, axis=1)
        return float(weight @ (np.sqrt(s) if l1 else s / (_SIGMA2 + s)))

    error = _residual(R, i, j, M)
    initial = value = cost(error)
    status = "iteration_limit"
    iterations = 0
    for _ in range(8 if l1 else 40):
        if np.max(np.abs(error)) < 1e-11:
            status = "zero_residual"
            break
        J = _linearization(R, i, j, error)
        if l1:
            delta = _l1_step(J, error, weight)
        else:
            s = np.sum(error**2, axis=1)
            scale = np.repeat(np.sqrt(_irls_weights(s, weight)), 3)
            delta = _least_squares(J.multiply(scale[:, None]).tocsr())(-error.ravel() * scale)
        if not np.isfinite(delta).all():
            raise RuntimeError("Nonfinite rotation update")
        if np.max(np.abs(delta)) < 1e-9:
            status = "small_step"
            break
        for k in range(15):
            proposal = R.copy()
            proposal[1:] = R[1:] @ Rotation.from_rotvec(delta.reshape(-1, 3) / 2**k).as_matrix()
            trial = _residual(proposal, i, j, M)
            reduced = cost(trial)
            if reduced < value:
                break
        else:
            status = "no_descent"
            break
        iterations += 1
        R, error = proposal, trial
        change = value - reduced
        value = reduced
        if change < 1e-9 * max(1e-12, value):
            status = "small_cost_change"
            break
    return R, dict(initial=initial, final=value, iterations=iterations, status=status)


def _maximum_tree(R, i, j, M, weight):
    """Kruskal retaining original edge indices, including parallel measurements."""
    parent = list(range(len(R)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    chosen = []
    graph = [[] for _ in R]
    for k in np.argsort(-weight, kind="stable"):
        a, b = i[k], j[k]
        p, q = root(a), root(b)
        if p == q:
            continue
        parent[q] = p
        chosen.append(int(k))
        graph[a].append((b, M[k]))
        graph[b].append((a, M[k].T))
        if len(chosen) == len(R) - 1:
            break
    if len(chosen) != len(R) - 1:
        raise ValueError("Disconnected rotation component")
    out = R.copy()
    pending = [(0, -1)]
    while pending:
        node, previous = pending.pop()
        for neighbor, rel in graph[node]:
            if neighbor != previous:
                out[neighbor] = rel @ out[node]
                pending.append((neighbor, node))
    return out, chosen


def _align(R, prior, reliable):
    """Choose a gauge from consistent visual endpoints, with a fixed anchor fallback."""
    quats = Rotation.from_matrix(R.transpose(0, 2, 1) @ prior).as_quat()
    quats[quats @ quats[0] < 0] *= -1
    if len(reliable):
        # Median suppresses individual badly oriented priors before averaging.
        reference = np.median(quats[reliable], axis=0)
        if np.linalg.norm(reference) > 1e-12:
            reference /= np.linalg.norm(reference)
            cos = np.abs(quats[reliable] @ reference)
            accepted = reliable[cos >= np.cos(np.deg2rad(8.0) / 2.0)]
            if len(accepted):
                chosen = quats[accepted].copy()
                chosen[chosen @ reference < 0] *= -1
                Q = Rotation.from_quat(chosen.mean(axis=0)).as_matrix()
                return R @ Q, accepted
    return R @ (R[0].T @ prior[0]), np.empty(0, dtype=int)


def _components(n, i, j):
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)


def average(scene, R, C, measurements):
    """Average lifted body rotations. Return unchanged body centers in the input frame."""
    started = time.perf_counter()
    prior = np.asarray(R, np.float64)
    n = len(prior)
    if not n or not np.isfinite(prior).all() or not np.isfinite(C).all():
        raise ValueError("Invalid rotation prior")
    prior = Rotation.from_matrix(prior).as_matrix()
    # A same-body match can be useful for tracks, but is a self-loop in RA.
    rows = [m for m in measurements if scene.body[m["i"]] != scene.body[m["j"]]]
    if not rows:
        raise ValueError("No visual rotation constraints between bodies")
    ids = np.array([(r["i"], r["j"]) for r in rows])
    a, b = ids.T
    left, right = np.asarray(scene.body)[a], np.asarray(scene.body)[b]
    visual = np.array([r["source"] == "visual" for r in rows])
    weights = np.array([r["weight"] for r in rows], np.float64)
    Rcb = np.asarray(scene.Rcb, np.float64)
    relative = Rcb[b].transpose(0, 2, 1) @ np.array([r["R_ra"] for r in rows]) @ Rcb[a]
    if not (np.isfinite(relative).all() and np.isfinite(weights).all() and (weights > 0).all()):
        raise ValueError("Invalid rotation edge or weight")
    relative = Rotation.from_matrix(relative).as_matrix()
    count, labels = _components(n, left, right)
    result = prior.copy()
    detail = []
    for label in range(count):
        nodes = np.flatnonzero(labels == label)
        idx = np.flatnonzero(labels[left] == label)
        use = idx[visual[idx]]
        if not len(use):
            raise ValueError(
                f"No visual rotation support for component {nodes.tolist()} (isolated or fallback only)"
            )
        endpoints = np.concatenate((left[use], right[use]))
        strength = np.bincount(endpoints, np.tile(weights[use], 2), minlength=n)
        anchor = int(np.argmax(strength))
        nodes = np.r_[anchor, nodes[nodes != anchor]]
        local = np.empty(n, dtype=int)
        local[nodes] = np.arange(len(nodes))
        i, j = local[left[idx]], local[right[idx]]
        M, w = relative[idx], weights[idx]
        current, tree = _maximum_tree(prior[nodes], i, j, M, w)
        current, l1 = _optimize(current, i, j, M, w, True)
        current, irls = _optimize(current, i, j, M, w, False)
        residual = np.degrees(np.linalg.norm(_residual(current, i, j, M), axis=1))
        good = visual[idx] & (residual <= 10.0)
        good &= np.array([not rows[k].get("conflict", False) for k in idx])
        reliable = np.union1d(i[good], j[good])
        result[nodes], aligned = _align(current, prior[nodes], reliable)
        detail.append(
            dict(
                bodies=nodes.tolist(),
                anchor=anchor,
                tree_view_pairs=ids[idx[tree]].tolist(),
                l1=l1,
                irls=irls,
                visual=int(len(use)),
                alignment="quaternion_mean" if len(aligned) else "anchor",
                aligned_bodies=nodes[aligned].tolist(),
            )
        )

    error = _residual(result, left, right, relative)
    degrees = np.degrees(np.linalg.norm(error, axis=1))
    keep = np.isfinite(degrees) & (degrees <= 10.0)
    retained, post_labels = _components(n, left[keep], right[keep])
    use = keep & visual
    nvisual, _ = _components(n, left[use], right[use])
    if not np.isin(np.arange(count), labels[left[use]]).all():
        raise ValueError("RA component left without visual support after residual check")
    unsupported = np.setdiff1d(np.arange(n), np.r_[left[use], right[use]])
    stats = dict(
        solver="sparse weighted L1 (ADMM) + SO(3) block IRLS",
        scipy_version=scipy.__version__,
        components=count,
        details=detail,
        visual=int(visual.sum()),
        fallback=int((~visual).sum()),
        same_body_skipped=len(measurements) - len(rows),
        planar=sum(bool(r.get("planar")) for r in rows),
        residual_view_pairs=ids.tolist(),
        residual_deg=[float(x) if np.isfinite(x) else None for x in degrees],
        rejected_pairs=ids[~keep].tolist(),
        components_after=retained,
        component_labels_after=post_labels.tolist(),
        visual_components_after=nvisual,
        unsupported_bodies=unsupported.tolist(),
        change_deg=np.degrees(
            Rotation.from_matrix(result @ prior.transpose(0, 2, 1)).magnitude()
        ).tolist(),
        elapsed_s=time.perf_counter() - started,
    )
    return result, np.array(C, dtype=np.float64, copy=True), stats

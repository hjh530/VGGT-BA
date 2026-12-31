"""Bounded ray-preserving four-parameter fit for a single calibrated view."""

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.optimize import LinearConstraint, minimize

from ..scene import transform
from . import inputs

LO, HI = 2**-0.5, 2**0.5


def design(uv, z, K, ref):
    """Return [1, X/ref, Y/ref, Z/ref] at integer-center grid coordinates."""
    ray = np.linalg.solve(K, np.column_stack([uv, np.ones(len(z))]).T).T
    return np.column_stack([np.ones(len(z)), (ray / ray[:, 2:]) * (z / ref)[:, None]])


def solve(base, valid, K, train):
    """Fit one positive denominator to a pre-scaled camera-Z raster.

    Use training observations only, with one row per real SfM measurement.
    Interpolate the input depth before computing the subpixel design row.
    An identity correction preserves the supplied scale on every fallback.
    """
    base = np.asarray(base, dtype=float)
    train = np.asarray(train, dtype=float)
    if base.ndim != 2 or valid.shape != base.shape or valid.dtype != bool:
        raise ValueError("Expected one depth image and a matching boolean mask")
    if not np.isfinite(base[valid]).all() or (base[valid] <= 0).any():
        raise ValueError("Expected finite positive depth on the valid domain")
    if train.ndim != 2 or train.shape[1] != 6 or not np.isfinite(train).all():
        raise ValueError("Invalid four-parameter observations")
    uv = train[:, 1:3]
    if (
        (train[:, 3:5] <= 0).any()
        or (uv < 0).any()
        or (uv > np.array(base.shape[::-1]) - 1).any()
    ):
        raise ValueError(
            "Expected in-bounds observations with positive depth and weight"
        )
    if not _supported(uv, valid).all():
        raise ValueError("Four-parameter observations lack valid depth support")
    samples = inputs.sample(np.where(valid, base, 0.0), uv)
    ref = np.median(base[valid]) if valid.any() else 1.0
    a = design(uv, samples, K, ref)
    w = train[:, 4].copy()
    if len(w):
        w /= w.sum()
    aw = a * np.sqrt(w[:, None])
    sv = np.linalg.svd(aw, compute_uv=False)
    rank = int(np.linalg.matrix_rank(aw)) if len(w) else 0
    attempts = []
    out = dict(
        d_ref=float(ref) if valid.any() else None,
        train=len(uv),
        rank=rank,
        sv=sv.tolist(),
        cond=float(sv[0] / sv[-1]) if rank == 4 else None,
        attempts=attempts,
        theta=[0.0] * 4,
        s=1.0,
        q=[0.0] * 3,
        g_min=1.0,
        g_max=1.0,
        near_bound=0.0,
    )
    if len(uv) < 16 or rank < 4:
        return base, dict(out, status="scale_support")
    Y, X = np.nonzero(valid)
    G = design(np.column_stack([X, Y]), base[valid], K, ref)
    delta = np.log(samples) - np.log(train[:, 3])
    extrema = np.unique(np.r_[G[:, 1:].argmin(0), G[:, 1:].argmax(0)])
    sigma = 0.05
    for prior in (1e-4, 0.01, 1.0):

        def obj(t):
            g = 1 + a @ t
            if np.any(g <= 0):
                return 1e40, np.zeros(4)
            r = (delta - np.log(g)) / sigma
            p = r.clip(-1.0, 1.0)
            return w @ (p * (r - 0.5 * p)) + 0.5 * prior * (t @ t), -a.T @ (
                w * p / (sigma * g)
            ) + prior * t

        H = np.vstack([a, G[extrema]])
        trace = dict(prior=prior)
        attempts.append(trace)
        for it in range(1, 65):
            C = np.vstack([H, [1.0, 0, 0, 0]])
            lb = np.r_[np.full(len(H), LO - 1 + 1e-9), -1 + 1e-5 + 1e-9]
            ub = np.r_[np.full(len(H), HI - 1 - 1e-9), np.inf]
            res = minimize(
                obj,
                np.zeros(4),
                jac=True,
                method="SLSQP",
                constraints=[LinearConstraint(C, lb, ub)],
                options={"ftol": 1e-10, "maxiter": 500},
            )
            t = res.x
            trace.update(rounds=it, reason=str(res.message), nit=int(res.nit))
            if not res.success or not np.isfinite(t).all() or t[0] + 1 < 1e-5:
                break
            g = 1 + G @ t
            ag = 1 + a @ t
            if (
                min(g.min(), ag.min()) >= LO - 1e-8
                and max(g.max(), ag.max()) <= HI + 1e-8
            ):
                corrected = base.copy()
                corrected[valid] /= g
                return corrected, dict(
                    out,
                    status="four_param",
                    theta=t.tolist(),
                    s=float(1 + t[0]),
                    q=(t[1:] / ref).tolist(),
                    g_min=float(g.min()),
                    g_max=float(g.max()),
                    near_bound=float(np.mean((g <= LO + 1e-5) | (g >= HI - 1e-5))),
                    objective=float(res.fun),
                    identity_objective=float(obj(np.zeros(4))[0]),
                )
            H = np.vstack([H, G[g.argmin()], G[g.argmax()]])
    return base, dict(out, status="scale_solver")


def _supported(u, valid):
    """Every bilinear corner with nonzero weight must be valid."""
    h, w = valid.shape
    X, Y = np.floor(u).astype(int).T
    dx, dy = u.T - np.stack([X, Y])
    valid4 = np.ones(len(X), bool)
    for a, wx in enumerate((1 - dx, dx)):
        for b, wy in enumerate((1 - dy, dy)):
            valid4 &= (wx * wy == 0) | valid[
                np.minimum(Y + b, h - 1), np.minimum(X + a, w - 1)
            ]
    return valid4


def observations(i, f, s, pts, raw, valid):
    """Select [row, grid u, grid v, camera Z, weight, point ID] observations.

    Use native measured pixels for sampling. Reprojection determines the
    quality of the correspondence, and may differ by up to two native pixels.
    """
    im = f["image"]
    index = f["index"]
    obs = im.point3D_ids >= 0
    pid = im.point3D_ids[obs].astype(np.int64)
    xy = im.xys[obs]
    if not len(pid):
        return np.empty((0, 6))
    if (pid > 2**53).any():
        raise ValueError("Point ID cannot be represented exactly in the anchor table")
    xyz = np.stack([pts[t].xyz for t in pid])
    camera = (xyz - f["C"]) @ f["R"].T
    Z = camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        pred = (camera @ f["K"].T)[:, :2] / Z[:, None]
    err = np.linalg.norm(pred - xy, axis=1)
    h, w = raw.shape
    grid = transform(s.Ad[index], xy) - 0.5
    good = (
        (Z > 0)
        & np.isfinite(Z)
        & (err <= 2)
        & (xy >= 0).all(1)
        & (xy < s.sizes[index]).all(1)
        & (grid >= 0).all(1)
        & (grid <= [w - 1, h - 1]).all(1)
    )
    # A subpixel observation can be masked in the native image even when
    # none of the lower-resolution depth sample centers are masked.
    masks = getattr(s, "feature_masks", None)
    if masks is not None and masks[index] is not None:
        x, y = np.floor(xy[good]).astype(int).T
        good[good] = masks[index][y, x]
    u = grid[good]
    X, Y = np.floor(u).astype(int).T
    valid = valid & np.isfinite(raw) & (raw > 0)
    valid4 = _supported(u, valid)
    log = np.log(np.where(valid, raw.astype(float), 1))
    hi = maximum_filter(
        np.where(valid, log, -np.inf), size=3, mode="constant", cval=-np.inf
    )
    lo = minimum_filter(
        np.where(valid, log, np.inf), size=3, mode="constant", cval=np.inf
    )
    keep = valid4 & (hi[Y, X] - lo[Y, X] <= 0.1)
    return np.column_stack(
        [np.full(len(u), i), u, Z[good], np.exp(-err[good] / 2), pid[good]]
    )[keep]

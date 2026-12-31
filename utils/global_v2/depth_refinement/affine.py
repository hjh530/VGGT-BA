"""Fit a bounded positive affine map to each calibrated depth or disparity image."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize


def solve(
    depth, valid, anchors, total_weight, n_views, *, inverse=False, regularize=False
):
    """Return a, b and a status. Identity preserves the initial per-frame scale."""
    if len(anchors) < 3:
        return 1.0, 0.0, "too_few_anchors"
    uv = anchors[:, [2, 1]].T
    x = map_coordinates(depth, uv, order=1, mode="nearest")
    target = anchors[:, 3]
    weights = anchors[:, 4] / total_weight
    if np.std(np.log(x)) < 1e-6:
        return 1.0, 0.0, "no_depth_span"

    # For X'=aX+b, X'/X is linear in 1/X. Optimizing its two endpoint
    # values bounds every valid pixel, including those beyond the anchors.
    z = depth[valid]
    q = z if inverse else 1 / z
    lo, hi = q.min(), q.max()
    if hi <= lo:
        return 1.0, 0.0, "no_depth_span"

    def basis(u):
        t = ((u if inverse else 1 / u) - lo) / (hi - lo)
        return np.stack([1 - t, t], axis=1)

    B = basis(x)
    if regularize:
        # Sample the amplitude prior at 16x16 cell centers, excluding mask holes.
        coords = [(np.arange(16) + 0.5) * s / 16 - 0.5 for s in depth.shape]
        grid = np.stack(np.meshgrid(*coords, indexing="ij")).reshape(2, -1)
        samples = map_coordinates(depth, grid, order=1, mode="nearest")
        prior = basis(samples[(samples >= z.min()) & (samples <= z.max())])

    base = np.log(x / target)
    sign = -1 if inverse else 1

    def objective(p):
        ratio = B @ p
        residual = base + sign * np.log(ratio)
        t = np.abs(residual)
        beta = 0.05
        loss = 0.25 * np.dot(
            weights, np.where(t < beta, t * t / (2 * beta), t - 0.5 * beta)
        )
        grad = 0.25 * sign * (B.T @ (weights * np.clip(residual / beta, -1, 1) / ratio))
        if regularize and len(prior):
            y = prior @ p
            loss += np.mean(np.log(y) ** 2) / n_views
            grad += 2 * (prior.T @ (np.log(y) / y)) / (len(y) * n_views)
        return loss * n_views, grad * n_views

    result = minimize(
        objective,
        np.ones(2),
        jac=True,
        method="L-BFGS-B",
        bounds=[(np.exp(-0.5), np.exp(0.5))] * 2,
        options=dict(gtol=1e-10, ftol=1e-14, maxiter=150, maxls=80),
    )
    if not result.success:
        return 1.0, 0.0, "solver_failed"
    b = (result.x[1] - result.x[0]) / (hi - lo)
    a = result.x[0] - lo * b
    if not a > 0 or not np.isfinite(a + b):
        return 1.0, 0.0, "invalid_slope"
    return a, b, "ok"


def refine(data, *, inverse=False, regularize=False):
    anchors = data["anchors"]
    total = anchors[:, 4].sum()
    depth = np.zeros_like(data["raw"], dtype=np.float32)
    params = np.empty((len(depth), 2))
    statuses = []
    for i, scale in enumerate(data["scales"]):
        z = data["raw"][i].astype(float) * scale
        valid = data["valid"][i]
        obs = anchors[anchors[:, 0] == i]
        a, b, status = solve(
            z, valid, obs, total, len(depth), inverse=inverse, regularize=regularize
        )
        params[i] = a, b
        statuses.append(status)
        d = z[valid]
        depth[i, valid] = d / (a + b * d) if inverse else a * d + b
    return depth, params, statuses

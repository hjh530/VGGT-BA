"""Read-only diagnostics on raw correspondences after two-view estimation."""

import numpy as np


def angular_gate(scene, matches):
    """Count depth-consistent matches under the uncorrected prediction."""
    r, c = scene.camera_poses(scene.R, scene.C)
    rays, xyz = [], []
    for i, uv in enumerate(scene.kp):
        d = scene.rays(i, uv)
        z, _ = scene.depth_samples(i, uv)
        rays.append(d @ r[i])
        xyz.append(c[i] + rays[-1] * (z / d[:, 2])[:, None])
    result = []
    for (i, j), m in matches.items():
        a, b = m[:, :2].astype(int).T
        good = np.ones(len(a), bool)
        for src, dst, f, g in ((i, j, a, b), (j, i, b, a)):
            v = xyz[src][f] - c[dst]
            norm = np.linalg.norm(v, axis=1)
            dot = np.sum(v * rays[dst][g], axis=1)
            good &= np.isfinite(dot) & (norm > 0) & (dot >= np.cos(np.deg2rad(1)) * norm)
        result.append(dict(i=i, j=j, raw=len(m), passed=int(good.sum())))
    return dict(
        threshold_deg=1.0,
        applied=False,
        passed=sum(p["passed"] for p in result),
        total=sum(p["raw"] for p in result),
        pairs=result,
    )

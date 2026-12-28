"""FP64 BATA and fixed-calibration BA with sparse point elimination.

Each observation touches one point and one body. The body variables are world
centers and (when enabled) left SO(3) increments on R_BW. The point-to-body
normal blocks are stored as BSR, including when several sensors see one point.
The only global factorization is of the reduced, gauge-fixed body system.
"""

from copy import copy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation


# Loss on squared block norm, scale, iteration cap, relative cost tolerance.
STAGES = {
    "gp": ("huber", 0.1, 100, 1e-5),
    "fixed": ("cauchy", 8.0, 10, 2e-3),
    "full": ("cauchy", 8.0, 100, 1e-5),
    "refine": ("huber", 4.0, 100, 1e-5),
}
_BATCH = 16384
_MIN_SQUARED_RANGE = 1e-24


def stage_config(mode="original"):
    """Create an independent schedule for one reconstruction."""
    if mode not in ("original", "cauchy1"):
        raise ValueError(f"Unknown solver schedule {mode}")
    config = STAGES.copy()
    if mode == "cauchy1":
        for stage in ("full", "refine"):
            config[stage] = ("cauchy", 1.0, *config[stage][2:])
    return config


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def _mv(matrix, vector):
    return np.einsum("...ij,...j->...i", matrix, vector)


def bata(d, v, *, jacobian=True):
    """Per-observation eliminated scale, residual and derivative wrt v=X-C-o."""
    d, v = np.asarray(d, np.float64), np.asarray(v, np.float64)
    s = _dot(v, v)
    valid = s > _MIN_SQUARED_RANGE
    quotient = np.divide(_dot(d, v), s, out=np.zeros_like(s), where=valid)
    alpha = np.maximum(1e-5, quotient)
    r = d - alpha[..., None] * v
    if not jacobian:
        return alpha, r, None
    grad = np.divide(
        d - 2 * alpha[..., None] * v,
        s[..., None],
        out=np.zeros_like(v),
        where=(quotient > 1e-5)[..., None],
    )
    J = -alpha[..., None, None] * np.eye(3) - v[..., :, None] * grad[..., None, :]
    return alpha, r, J


def _loss(r, kind, scale):
    """Return sum of 0.5*rho(s) and one IRLS weight rho'(s) per block."""
    s = _dot(r, r)
    a2 = scale * scale
    if kind == "huber":
        mag = np.sqrt(s)
        rho = np.where(s <= a2, s, 2 * scale * mag - a2)
        weight = scale / np.maximum(mag, scale)
    elif kind == "cauchy":
        rho = a2 * np.log1p(s / a2)
        weight = 1.0 / (1.0 + s / a2)
    else:
        raise ValueError(f"Unknown loss {kind}")
    return 0.5 * float(np.sum(rho)), weight


def _project(y, Rbw, Rcb, tcb, K, k, *, rotate, jacobian=True):
    """y=R_BW(X-C_B). Return native pixels, d/dX and d/d(C_B,omega_B)."""
    zc = _mv(Rcb, y) + tcb
    z = zc[:, 2]
    if np.any(np.abs(z) < 1e-12):
        raise FloatingPointError("Singular projection at camera Z=0")
    xy = zc[:, :2] / z[:, None]
    factor = 1.0 + k * _dot(xy, xy)
    focal = K[:, [0, 1], [0, 1]]
    uv = K[:, :2, 2] + focal * factor[:, None] * xy
    if not jacobian:
        return uv, None, None
    # d[fx (1+k r²) x, fy (1+k r²) y]/d[x,y] including the cross term.
    D = factor[:, None, None] * np.eye(2) + (2 * k)[:, None, None] * xy[:, :, None] * xy[:, None, :]
    D *= (focal / z[:, None])[:, :, None]
    Jcam = np.concatenate((D, -_mv(D, xy)[:, :, None]), axis=2)
    Jbody = Jcam @ Rcb
    Jp = Jbody @ Rbw
    # d exp(omega) y / d omega = -[y]_x. The lever arm lives in the
    # body frame. The rotation derivative must use y, before adding t_CB.
    Jc = np.concatenate((-Jp, np.cross(y[:, None, :], Jbody)), axis=2) if rotate else -Jp
    return uv, Jp, Jc


def estimate_solver_bytes(n_bodies, n_points, n_obs, stage="full"):
    """Temporary working memory including BSR copies and possible LU fill."""
    width = 6 if stage in ("full", "refine") else 3
    return int(
        1600 * n_points
        + (256 + 3 * 8 * width * 5) * n_obs
        + 128 * (width * n_bodies) ** 2
        + 2304 * min(n_obs, _BATCH)
    )


def _pycolmap_capabilities():
    try:
        import pycolmap
    except ImportError:
        return {"version": None}
    opts = pycolmap.BundleAdjustmentOptions()
    config = pycolmap.BundleAdjustmentConfig()
    return dict(
        version=pycolmap.__version__,
        constant_rig_from_world_rotation=hasattr(opts, "constant_rig_from_world_rotation"),
        set_constant_center_component=hasattr(config, "set_constant_center_component"),
    )


class _Observations:
    """Track-major observation arrays. Stable ids index native pixel arrays."""

    def __init__(self, scene, R, C, tracks, stage, *, kernel):
        self.scene = scene
        self.stage = stage
        # Kept by subset() when rebuilding the undamped scale test.
        self.kernel = kernel
        self.nb = len(C)
        self.width = 6 if stage in ("full", "refine") else 3
        n_views = len(scene.body)
        sizes = np.fromiter(map(len, tracks), np.int64, count=len(tracks))
        if np.any(sizes < 2):
            raise ValueError("Each point must have at least two observations")
        self.indptr = np.r_[0, sizes.cumsum()]
        self.point = np.repeat(np.arange(len(tracks)), sizes)
        ids = np.fromiter(
            (idx for track in tracks for obs in track for idx in obs),
            dtype=np.int64,
            count=2 * len(self.point),
        ).reshape(-1, 2)
        i, f = ids.T
        if np.any(i < 0) or np.any(i >= n_views) or np.any(f < 0):
            raise ValueError("Invalid observation id")
        order = np.lexsort((self.point, i))
        if np.any((np.diff(self.point[order]) == 0) & (np.diff(i[order]) == 0)):
            raise ValueError("Two features from the same view in one track")
        self.view = i.copy()
        self.body = np.asarray(scene.body, int)[i]
        if np.any(self.body < 0) or np.any(self.body >= self.nb):
            raise ValueError("Invalid body index")
        self.uv = np.empty((len(i), 2))
        self.direction = np.empty((len(i), 3))
        self.view_support = np.bincount(i, minlength=n_views)
        self.support = np.bincount(self.body, minlength=self.nb)
        start = 0
        for view, count in enumerate(self.view_support):
            if count == 0:
                continue
            indices = order[start : start + count]
            ids_in_view = f[indices]
            if ids_in_view.max() >= len(scene.kp[view]):
                raise ValueError(f"Feature id out of bounds in view {view}")
            if len(np.unique(ids_in_view)) != count:
                raise ValueError(f"A feature belongs to multiple tracks in view {view}")
            self.uv[indices] = scene.kp[view][ids_in_view]
            Rcw = scene.Rcb[view] @ R[scene.body[view]]
            ray = np.asarray(scene.rays(view, self.uv[indices]), np.float64)
            self.direction[indices] = ray @ Rcw
            start += count
        norms = np.linalg.norm(self.direction, axis=1)
        if not (np.isfinite(self.uv).all() and np.isfinite(norms).all() and norms.min() > 0):
            raise ValueError("Non-finite observations or invalid unit bearings")
        self.direction /= norms[:, None]
        # C_camera = C_body + offset, constant only while rotation is fixed.
        self.offset = -_mv((scene.Rcb @ R[scene.body]).transpose(0, 2, 1), scene.tcb)
        self.check_connectivity()

    def check_connectivity(self):
        # A star per point has the same components as its observation clique.
        base = self.body[self.indptr[:-1]][self.point]
        graph = sparse.coo_matrix(
            (np.ones(len(self.body), bool), (base, self.body)), shape=(self.nb, self.nb)
        )
        ncc, labels = sparse.csgraph.connected_components(graph, directed=False)
        if ncc != 1 or np.any(self.support == 0):
            missing = np.flatnonzero(self.support == 0).tolist()
            raise ValueError(
                f"Disconnected observation graph: components={ncc}, "
                f"body_labels={labels.tolist()}, unsupported_bodies={missing}"
            )

    def subset(self, rows, bodies, counts):
        """Reindex active observations before rebuilding all normal blocks."""
        obs = copy(self)
        obs.nb = len(bodies)
        obs.direction, obs.uv, obs.view = (
            self.direction[rows],
            self.uv[rows],
            self.view[rows],
        )
        obs.body = np.searchsorted(bodies, self.body[rows])
        obs.support = np.bincount(obs.body, minlength=obs.nb)
        obs.view_support = np.bincount(obs.view, minlength=len(self.view_support))
        obs.indptr = np.r_[0, counts.cumsum()]
        obs.point = np.repeat(np.arange(len(counts)), counts)
        obs.check_connectivity()
        return obs

    def _residual(self, sel, R, C, X, jacobian):
        b, i = self.body[sel], self.view[sel]
        v = X[self.point[sel]] - C[b]
        if self.stage == "gp":
            v -= self.offset[i]
            alpha, residual, Jp = bata(self.direction[sel], v, jacobian=jacobian)
            return (
                residual,
                Jp,
                -Jp if jacobian else None,
                np.count_nonzero(_dot(v, v) <= _MIN_SQUARED_RANGE),
                np.count_nonzero(alpha == 1e-5),
            )
        scene = self.scene
        Rbw = R[b]
        uv, Jp, Jc = _project(
            _mv(Rbw, v),
            Rbw,
            scene.Rcb[i],
            scene.tcb[i],
            scene.K[i],
            scene.radial[i],
            rotate=self.width == 6,
            jacobian=jacobian,
        )
        return uv - self.uv[sel], Jp, Jc, 0, 0

    def linearize(self, R, C, X, *, jacobian=True):
        """Accumulate small normal blocks by bounded batches of observations."""
        w = self.width
        if jacobian:
            Hcc = np.zeros((self.nb, w, w))
            Hpp = np.zeros((len(X), 3, 3))
            cross = np.empty((len(self.view), 3, w))
            gc, gp = np.zeros((self.nb, w)), np.zeros_like(X)
        cost = 0.0
        degenerate = clamped = 0
        for start in range(0, len(self.view), _BATCH):
            sel = slice(start, start + _BATCH)
            r, Jp, Jc, near, clipped = self._residual(sel, R, C, X, jacobian)
            degenerate += near
            clamped += clipped
            value, weight = _loss(r, *self.kernel)
            cost += value
            if jacobian:
                p, b = self.point[sel], self.body[sel]
                wp = Jp.transpose(0, 2, 1) * weight[:, None, None]
                wc = Jc.transpose(0, 2, 1) * weight[:, None, None]
                np.add.at(gp, p, _mv(wp, r))
                np.add.at(gc, b, _mv(wc, r))
                np.add.at(Hpp, p, wp @ Jp)
                np.add.at(Hcc, b, wc @ Jc)
                cross[sel] = wp @ Jc
        if not np.isfinite(cost):
            raise FloatingPointError("Non-finite robust cost")
        if not jacobian:
            return cost
        Hpc = sparse.bsr_matrix((cross, self.body, self.indptr), shape=(3 * len(X), w * self.nb))
        # When several sensors on the same body see one point, aggregate their
        # cross blocks before applying the point-block inverse.
        Hpc.sum_duplicates()
        return _Normal(Hcc, Hpp, Hpc, gc, gp, cost, int(degenerate), int(clamped))


class ObservabilityError(ValueError):
    """The residuals cannot determine all requested parameters."""


def _diag(blocks):
    return np.diagonal(blocks, axis1=1, axis2=2)


def _damped(blocks, damping):
    result = blocks.copy()
    i = np.arange(blocks.shape[1])
    result[:, i, i] *= 1.0 + damping
    return result


@dataclass
class _Normal:
    Hcc: np.ndarray
    Hpp: np.ndarray
    Hpc: sparse.bsr_matrix
    gc: np.ndarray
    gp: np.ndarray
    cost: float
    degenerate: int
    clamped: int

    def schur(self, damping):
        """Block-diagonal point inverse, Schur matrix and reduced RHS."""
        if damping == 0.0:
            eig = np.linalg.eigvalsh(self.Hpp)
            bad = np.flatnonzero(eig[:, 0] <= 1e-12 * eig[:, -1])
            if len(bad):
                raise ObservabilityError(
                    f"Rank-deficient point blocks: {len(bad)}, first point ids {bad[:8].tolist()}"
                )
        P = np.linalg.inv(_damped(self.Hpp, damping))
        n = len(self.Hcc)
        A = sparse.bsr_matrix(
            (_damped(self.Hcc, damping), np.arange(n), np.arange(n + 1)),
            shape=(self.gc.size, self.gc.size),
        )
        B = self.Hpc
        row = np.repeat(np.arange(len(P)), np.diff(B.indptr))
        PB = sparse.bsr_matrix((P[row] @ B.data, B.indices, B.indptr), shape=B.shape)
        S = (A - B.T @ PB).tocsc()
        rhs = B.T @ _mv(P, self.gp).ravel() - self.gc.ravel()
        return P, S, rhs

    def solve_reduced(self, free, system):
        """Symmetric equilibration keeps translations and rotations comparable."""
        _, S, rhs = system
        mask = free.ravel()
        out = np.zeros_like(self.gc)
        if not np.any(mask):
            return out
        D = _diag(self.Hcc)[free]
        if np.any(D <= 0.0) or not np.isfinite(D).all():
            raise ObservabilityError("Unsupported pose variable")
        inv_sqrt = 1.0 / np.sqrt(D)
        scale = sparse.diags(inv_sqrt, format="csc")
        reduced = (scale @ S[mask][:, mask] @ scale).tocsc()
        try:
            lu = splu(
                reduced,
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
        except RuntimeError as exc:
            raise ObservabilityError("Singular pose Schur complement") from exc
        pivots = np.abs(lu.U.diagonal())
        if not np.isfinite(pivots).all() or pivots.min() < 1e-12:
            raise ObservabilityError("Rank-deficient pose Schur complement")
        out[free] = inv_sqrt * lu.solve(inv_sqrt * rhs[mask])
        return out

    def step(self, free, damping):
        system = self.schur(damping)
        dc = self.solve_reduced(free, system)
        dp = -_mv(system[0], self.gp + (self.Hpc @ dc.ravel()).reshape(-1, 3))
        predicted = 0.5 * (
            np.sum(dc * (damping * _diag(self.Hcc) * dc - self.gc))
            + np.sum(dp * (damping * _diag(self.Hpp) * dp - self.gp))
        )
        return dc, dp, predicted


def _metric_scale(obs, R, C, X, normal, system):
    """Test the undamped geometry with only a single reference pose removed."""
    evidence = dict(synchronous_bodies=[], excluded_bodies=[], rank_test="not run")
    if not obs.scene.metric:
        evidence["reason"] = "model units"
        return False, evidence

    # A point seen only at one timestamp can have metric depth without
    # constraining any inter-body motion. Remove such tracks and weak bodies
    # together until the remaining observations support each other.
    s = obs.scene
    forward = (s.Rcb @ R[s.body])[:, 2]
    rows = np.empty(len(obs.body), bool)
    for start in range(0, len(rows), _BATCH):
        sel = slice(start, start + _BATCH)
        i = obs.view[sel]
        depth = _dot(forward[i], X[obs.point[sel]] - C[obs.body[sel]]) + s.tcb[i, 2]
        rows[sel] = depth > 0
    starts = obs.indptr[:-1]
    while True:
        if obs.nb > 1:
            lo = np.minimum.reduceat(np.where(rows, obs.body, obs.nb), starts)
            hi = np.maximum.reduceat(np.where(rows, obs.body, -1), starts)
            rows &= (hi > lo)[obs.point]
        else:
            rows &= (np.add.reduceat(rows, starts) >= 2)[obs.point]
        support = np.bincount(obs.body[rows], minlength=obs.nb)
        strong = support >= (3 if obs.width == 6 else 2)
        if not np.any((support > 0) & ~strong):
            break
        rows &= strong[obs.body]
    bodies = np.flatnonzero(strong)
    counts = np.add.reduceat(rows, starts)
    points = counts > 0
    # Centers are compared in the body frame, only within one observed time.
    views = np.unique(obs.view[rows])
    centers = -_mv(s.Rcb[views].transpose(0, 2, 1), s.tcb[views])
    low = np.full((obs.nb, 3), np.inf)
    high = -low.copy()
    np.minimum.at(low, s.body[views], centers)
    np.maximum.at(high, s.body[views], centers)
    synchronized = np.flatnonzero(np.max(high - low, axis=1) > 1e-12)
    evidence.update(
        observations=int(rows.sum()),
        points=int(points.sum()),
        excluded_bodies=np.flatnonzero(~strong).tolist(),
        synchronous_bodies=synchronized.tolist(),
    )
    if not len(synchronized):
        evidence["reason"] = "no supported synchronous optical baseline"
        return False, evidence
    try:
        if not rows.all():
            # Dropping only pose columns retains fixed residuals in the point
            # normal blocks and can spuriously constrain the scale direction.
            obs = obs.subset(rows, bodies, counts[points])
            normal = obs.linearize(R[bodies], C[bodies], X[points])
            system = normal.schur(0.0)
        anchor = int(np.argmax(obs.support))
        evidence["reference_body"] = int(bodies[anchor])
        free = np.ones_like(normal.gc, dtype=bool)
        free[anchor] = False
        normal.solve_reduced(free, system)
        # Explicit scale tangent about the reference optical center. The
        # undamped Schur form lets XYZ adjust freely along this perturbation.
        _, first = np.unique(s.body[views], return_index=True)
        optical = C[bodies] + _mv(R[bodies].transpose(0, 2, 1), centers[first])
        tangent = np.zeros_like(normal.gc)
        tangent[:, :3] = optical - optical[anchor]
        energy = float(np.sum(_diag(normal.Hcc) * tangent**2))
        if energy > 0:
            strength = float(tangent.ravel() @ (system[1] @ tangent.ravel())) / energy
            if not np.isfinite(strength) or strength <= 1e-12:
                raise ObservabilityError("Unconstrained optical scale direction")
            evidence["scale_direction_ratio"] = strength
    except (ValueError, np.linalg.LinAlgError) as exc:
        evidence.update(rank_test="failed", reason=str(exc))
        return False, evidence
    evidence.update(rank_test="passed", reason="synchronous baseline and full undamped rank")
    return True, evidence


def _gauge(obs, R, C, X, normal):
    """Choose gauge on the undamped geometry, before LM may hide null modes."""
    strong = obs.support >= (3 if obs.width == 6 else 2)
    if not np.any(strong):
        raise ObservabilityError("No body has sufficient support for an anchor")
    if obs.stage == "gp" and not np.all(strong):
        raise ObservabilityError(f"Unobservable GP bodies: {np.flatnonzero(~strong).tolist()}")
    anchor = int(np.argmax(obs.support))
    gauge = dict(
        reference_body=anchor,
        reference_center=C[anchor].tolist(),
        reference_rotation=anchor if obs.width == 6 else None,
        scale_body=None,
        scale_axis=None,
        baseline_component=None,
        weak_bodies=np.flatnonzero(~strong).tolist(),
        numerical_scale_gauge="none",
    )
    measured = obs.direction
    first = obs.indptr[:-1][obs.point]
    if not np.any(np.linalg.norm(np.cross(measured, measured[first]), axis=1) > 1e-8):
        raise ObservabilityError("No parallax in observed directions (pure rotation)")
    camera_C = C[obs.body] + obs.offset[obs.view]
    if np.max(np.ptp(camera_C, axis=0)) <= 1e-12:
        raise ObservabilityError("No baseline between observed cameras")
    system = normal.schur(0.0)
    gauge["scale_observable"], gauge["scale_evidence"] = _metric_scale(obs, R, C, X, normal, system)

    # Separately, the solver fixes under-supported poses. These constraints
    # may already remove the numerical null mode, even in a monocular scene.
    free = np.repeat(strong[:, None], obs.width, axis=1)
    free[anchor] = False
    if obs.scene.metric or not strong.all():
        try:
            normal.solve_reduced(free, system)
        except ObservabilityError:
            pass
        else:
            return free, gauge

    # Only choose a baseline with common observed rays and true parallax.
    anchor_obs = np.flatnonzero(obs.body == anchor)
    reference = np.full(len(obs.indptr) - 1, -1, int)
    reference[obs.point[anchor_obs]] = anchor_obs
    refs = reference[obs.point]
    valid = (refs >= 0) & (obs.body != anchor) & strong[obs.body]
    valid &= np.linalg.norm(np.cross(measured, measured[refs]), axis=1) > 1e-8
    if not valid.any():
        raise ObservabilityError("Reference body has no observed baseline with parallax")
    # Choose a component that moves under optical-center scaling even when
    # lever arms vary between observations. The variable itself is C_body.
    baselines = camera_C[valid] - camera_C[refs[valid]]
    k = int(np.argmax(np.linalg.norm(baselines, axis=1)))
    other = int(obs.body[valid][k])
    axis = int(np.argmax(np.abs(baselines[k])))
    if abs(baselines[k, axis]) <= 1e-12:
        raise ObservabilityError("Zero baseline for scale gauge")
    free[other, axis] = False
    gauge.update(
        scale_body=other,
        scale_axis=axis,
        baseline_component=float(C[other, axis] - C[anchor, axis]),
        optical_baseline_component=float(baselines[k, axis]),
        numerical_scale_gauge="baseline component",
    )
    normal.solve_reduced(free, system)
    return free, gauge


def solve(scene, R, C, X, tracks, stage, *, config=None, max_iter=None, memory_mb=None):
    """Solve one stage, returning independent R_BW, C_B, XYZ copies and stats.

    No data term for previous centers, depths, motion or rotations is added.
    The anchor is held directly in world coordinates, so the relative scale
    component also remains exactly fixed in the output coordinate frame.
    """
    started = perf_counter()
    if stage not in STAGES:
        raise ValueError(f"Expected stage in {tuple(STAGES)}")
    schedule = STAGES if config is None else config
    if stage not in schedule:
        raise ValueError(f"Solver schedule missing {stage}")
    loss, scale, cap, tol = schedule[stage]
    if (
        not isinstance(cap, int)
        or cap < 1
        or not np.isfinite([scale, tol]).all()
        or scale <= 0
        or tol <= 0
    ):
        raise ValueError(f"Invalid solver settings for {stage}")
    limit = cap if max_iter is None else min(int(max_iter), cap)
    if limit < 1:
        raise ValueError("At least one solver iteration is required")
    if not len(tracks) or len(tracks) != len(X):
        raise ValueError("No valid tracks or inconsistent track and point counts")
    nobs = sum(map(len, tracks))
    estimate = estimate_solver_bytes(len(C), len(tracks), nobs, stage)
    if hasattr(scene, "limit"):
        scene.budget(scene.base + estimate + sum(a.nbytes for a in scene.kp), f"{stage} solver")
    if memory_mb is not None and estimate > memory_mb * 1024**2:
        raise MemoryError(
            f"{stage} estimated solver working set {estimate / 2**20:.1f} "
            f"MiB exceeds budget {memory_mb} MiB"
        )
    R, C, X = (np.array(a, dtype=np.float64, copy=True) for a in (R, C, X))
    if (
        not len(C)
        or R.shape != (len(C), 3, 3)
        or C.shape != (len(C), 3)
        or X.shape != (len(tracks), 3)
        or not all(np.isfinite(a).all() for a in (R, C, X))
    ):
        raise ValueError("Invalid poses or point arrays")
    capabilities = _pycolmap_capabilities()
    obs = _Observations(scene, R, C, tracks, stage, kernel=(loss, scale))
    normal = obs.linearize(R, C, X)
    free, gauge = _gauge(obs, R, C, X, normal)
    initial = cost = normal.cost
    fixed = np.flatnonzero(~free.any(axis=1)).tolist()
    optimized = np.flatnonzero(free.any(axis=1)).tolist()
    damping, multiplier = 1e-4, 2.0
    status = "iteration_limit"
    accepted = attempts = near = clipped = 0
    history = [cost]
    for _ in range(limit):
        if normal is None:
            normal = obs.linearize(R, C, X)
        near += normal.degenerate
        clipped += normal.clamped
        gradient = max(np.max(np.abs(normal.gc[free]), initial=0.0), np.abs(normal.gp).max())
        if gradient <= 1e-12 or cost <= 1e-24:
            status = "stationary"
            break
        dc, dp, predicted = normal.step(free, damping)
        attempts += 1
        if not np.isfinite(predicted) or predicted <= 0.0:
            raise RuntimeError(f"{stage}: invalid linearized decrease")
        new_C = C + dc[:, :3]
        new_X = X + dp
        new_R = R
        if obs.width == 6:
            new_R = R.copy()
            new_R[optimized] = Rotation.from_rotvec(dc[optimized, 3:]).as_matrix() @ R[optimized]
        try:
            trial = obs.linearize(new_R, new_C, new_X, jacobian=False)
        except FloatingPointError:
            trial = np.inf
        gain = (cost - trial) / predicted
        if gain > 0.0:
            relative = (cost - trial) / cost
            R, C, X, cost = new_R, new_C, new_X, trial
            history.append(cost)
            accepted += 1
            normal = None
            damping = max(1e-14, damping * max(1.0 / 3, 1.0 - (2 * min(gain, 1.0) - 1.0) ** 3))
            multiplier = 2.0
            if relative <= tol:
                status = "function_tolerance"
                break
        elif predicted <= np.finfo(float).eps * max(cost, 1e-15):
            status = "numerical_precision"
            break
        else:
            damping *= multiplier
            multiplier *= 2.0
            if damping > 1e16:
                raise RuntimeError(f"{stage}: repeatedly rejected LM steps")
    if status == "iteration_limit" and not accepted:
        raise RuntimeError(f"{stage}: iteration limit reached without a successful step")
    if normal is None:
        normal = obs.linearize(R, C, X)
    # Reject a collapsed solution, even if regularization made the steps solvable.
    system = normal.schur(0.0)
    normal.solve_reduced(free, system)
    if stage == "full" and scene.metric and accepted:
        # Localization relies on the support at the returned poses.
        gauge["scale_observable"], gauge["scale_evidence"] = _metric_scale(obs, R, C, X, normal, system)
    stats = dict(
        stage=stage,
        solver="block IRLS LM / sparse Schur / SuperLU",
        scipy_version=scipy.__version__,
        pycolmap=capabilities,
        dtype="float64",
        loss=loss,
        loss_scale=scale,
        loss_unit=("direction" if stage == "gp" else "native_px"),
        block_dim=3 if stage == "gp" else 2,
        variables=["C", "XYZ"] + (["R"] if obs.width == 6 else []),
        n_variables=int(free.sum() + X.size),
        n_observations=nobs,
        n_points=len(X),
        n_bodies=len(C),
        components=1,
        support_by_body=obs.support.tolist(),
        support_by_view=obs.view_support.tolist(),
        unsupported_views=np.flatnonzero(obs.view_support == 0).tolist(),
        fixed_bodies=fixed,
        optimized_bodies=optimized,
        gauge=gauge,
        function_tolerance=tol,
        max_iterations=limit,
        initial_cost=initial,
        final_cost=cost,
        accepted_costs=history,
        iterations=attempts,
        accepted_steps=accepted,
        termination=status,
        converged=status != "iteration_limit",
        near_zero_range_evaluations=near,
        clamped_alpha_evaluations=clipped,
        estimated_peak_bytes=estimate,
        seconds=perf_counter() - started,
    )
    return R, C, X, stats

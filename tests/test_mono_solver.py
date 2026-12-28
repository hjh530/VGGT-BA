"""Verify the objective evaluated by the real solver for each kernel schedule."""

import numpy as np
import pytest

from test_global_solver import _perturb, _scene
from utils.global_v2 import solver


ORIGINAL = {
    "gp": ("huber", 0.1, 100, 1e-5),
    "fixed": ("cauchy", 8.0, 10, 2e-3),
    "full": ("cauchy", 8.0, 100, 1e-5),
    "refine": ("huber", 4.0, 100, 1e-5),
}
MONO = dict(ORIGINAL, full=("cauchy", 1.0, 100, 1e-5), refine=("cauchy", 1.0, 100, 1e-5))


def test_independent_schedules_leave_original_unchanged():
    first = solver.stage_config("cauchy1")
    assert first == MONO
    first.clear()
    assert solver.stage_config("cauchy1") == MONO
    assert solver.stage_config("original") == solver.STAGES == ORIGINAL
    with pytest.raises(ValueError, match="schedule"):
        solver.stage_config("typo")


def _cost(scene, R, C, X, stage, kind, scale):
    """Evaluate each 2D pixel or 3D direction block independently of IRLS."""
    total = 0.0
    for i, measured in enumerate(scene.kp):
        camera = (X - C[i]) @ R[i].T
        if stage == "gp":
            ray = scene.rays(i, measured)
            alpha = (camera * ray).sum(1) / (camera**2).sum(1)
            error = ray - np.maximum(alpha, 1e-5)[:, None] * camera
        else:
            error = scene.project(i, camera) - measured
        norm = np.linalg.norm(error, axis=1)
        if kind == "cauchy":
            total += 0.5 * scale**2 * np.log1p((norm / scale) ** 2).sum()
        else:
            clipped = np.minimum(norm, scale)
            total += (clipped * (norm - 0.5 * clipped)).sum()
    return total


@pytest.mark.parametrize("stage", list(MONO))
@pytest.mark.parametrize("mode", ["original", "cauchy1"])
def test_initial_and_accepted_costs_and_limits(stage, mode):
    scene, R, C, X, tracks = _scene()
    scene.kp[0][0] += [90, 120] if stage == "gp" else [6, 8]
    K = scene.K.copy()
    config = solver.stage_config(mode) if mode == "cauchy1" else None
    kind, scale, cap, tol = (MONO if mode == "cauchy1" else ORIGINAL)[stage]
    r, c, x, stats = solver.solve(scene, R, C, X, tracks, stage, config=config)
    assert (
        stats["loss"],
        stats["loss_scale"],
        stats["max_iterations"],
        stats["function_tolerance"],
    ) == (kind, scale, cap, tol)
    assert stats["loss_unit"] == ("direction" if stage == "gp" else "native_px")
    assert stats["n_observations"] == len(X) * len(R)
    assert stats["accepted_steps"] > 0
    assert stats["initial_cost"] == pytest.approx(_cost(scene, R, C, X, stage, kind, scale))
    assert stats["final_cost"] == pytest.approx(_cost(scene, r, c, x, stage, kind, scale))
    np.testing.assert_array_equal(scene.K, K)
    if stage in ("gp", "fixed"):
        np.testing.assert_array_equal(r, R)
    if mode == "cauchy1" and stage in ("full", "refine"):
        # One (6,8) residual has a single squared norm 100. It is downweighted
        # but remains in the system even though its norm exceeds one pixel.
        assert stats["initial_cost"] == pytest.approx(0.5 * np.log1p(100))


@pytest.mark.parametrize(
    "cap,tol,status", [(1, 1e-8, "iteration_limit"), (10, 1.0, "function_tolerance")]
)
def test_per_run_limit_and_tolerance_reach_the_iteration_loop(cap, tol, status):
    scene, R, C, X, tracks = _scene()
    config = solver.stage_config("cauchy1")
    config["fixed"] = ("cauchy", 8.0, cap, tol)
    _, _, _, stats = solver.solve(scene, *_perturb(R, C, X), tracks, "fixed", config=config)
    assert stats["iterations"] == 1
    assert stats["termination"] == status
    assert solver.STAGES == ORIGINAL


@pytest.mark.parametrize("stage", ["full", "refine"])
def test_cauchy1_preserves_undamped_rank_failure(stage):
    scene, R, C, X, tracks = _scene()
    with pytest.raises(solver.ObservabilityError, match="Schur"):
        solver.solve(scene, R, C, X[:3], tracks[:3], stage, config=solver.stage_config("cauchy1"))

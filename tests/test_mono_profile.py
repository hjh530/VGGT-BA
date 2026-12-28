"""Exercise the CLI, real verification/BA, snapshot boundaries and strict export."""

import json
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from run_ba import parse_args
from test_global_association_pipeline import _check_model, _freeze_first, _scene, _snapshot, _target
from utils.global_v2 import matching, pipeline, solver
from utils.global_v2.scene import sha


PROFILE = ["--profile", "mono_raco"]


def test_resolve_and_preserve_defaults():
    base = parse_args([])
    assert (base.pipeline, base.features, base.sp_res, base.topk, base.max_iter) == (
        "legacy",
        "superpoint",
        1600,
        500,
        150,
    )
    ordinary = parse_args(["--pipeline", "global_v2"])
    assert (ordinary.profile, ordinary.features, ordinary.ba_kernels) == (
        None,
        "superpoint",
        "original",
    )
    mono = parse_args(PROFILE)
    assert (mono.pipeline, mono.features, mono.pair_mode, mono.association_policy, mono.ba_kernels) == (
        "global_v2",
        "raco-dedode-loma-r",
        "geometry",
        "strict",
        "cauchy1",
    )
    control = parse_args([*PROFILE, "--features", "superpoint", "--ba_kernels", "original"])
    assert control.profile_overrides == dict(features="superpoint", ba_kernels="original")
    assert parse_args(["--pipeline", "global_v2"]).ba_kernels == "original"


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--pipeline", "legacy"),
        ("--pair_mode", "prior"),
        ("--association_policy", "legacy"),
        ("--topk", "500"),
        ("--max_iter", "10"),
        ("--sp_res", "800"),
    ],
)
def test_conflicts_are_explicit(flag, value):
    with pytest.raises(SystemExit):
        parse_args([*PROFILE, flag, value])


def test_pair_config_and_external_loops_cannot_bypass_degree_limit(tmp_path):
    args = parse_args(PROFILE)
    cfg = matching.pair_config(args)
    assert [
        cfg[k]
        for k in (
            "grid_size",
            "visibility_threshold",
            "min_visible_points",
            "min_parallax_deg",
            "min_baseline_ratio",
            "max_pairs_per_image",
        )
    ] == [16, 0.10, 8, 1.5, 0.02, 39]
    s = SimpleNamespace(names=[str(i) for i in range(41)])
    args.pairs_file, args.loops = tmp_path / "pairs", tmp_path / "loops"
    args.pairs_file.write_text("".join(f"0 {i}\n" for i in range(1, 40)))
    args.loops.write_text("0 40\n")
    with pytest.raises(ValueError, match="39"):
        matching.proposals(s, args)


def _args(root, out, *opts):
    pairs = root / "all.txt"
    if not pairs.exists():
        names = [v["name"] for v in json.loads((root / "manifest.json").read_text())["views"]]
        pairs.write_text("".join(f"{a} {b}\n" for a, b in combinations(names, 2)))
    return parse_args(
        [
            *PROFILE,
            "--pairs_file",
            str(pairs),
            "--scene",
            str(root),
            "--manifest",
            str(root / "manifest.json"),
            "--output",
            str(out),
            "--no_gt",
            *map(str, opts),
        ]
    )


def _forbid(*args, **kwargs):
    pytest.fail("unexpected inference or verification")


@pytest.mark.parametrize("two_cores", [False, True], ids=["complete", "merge"])
def test_no_gt_fixed_forks_and_verified_single_bridge(tmp_path, monkeypatch, two_cores):
    root = tmp_path / "input"
    extract = _scene(root, two_cores)

    def features(s, sources, name):
        assert name == "raco-dedode-loma-r"
        return extract(s, sources, "superpoint")

    monkeypatch.setattr(matching, "extract", features)
    fixed = tmp_path / "fixed"
    pipeline.run(_args(root, fixed, "--stop_after", "fixed"))
    monkeypatch.setattr(matching, "extract", _forbid)
    monkeypatch.setattr(pipeline.rotation, "verify", _forbid)
    for mode in ("original", "cauchy1"):
        out = tmp_path / mode
        with _freeze_first(two_cores, False):
            pipeline.run(
                _args(root, out, "--resume", fixed, "--resume_after", "fixed", "--ba_kernels", mode)
            )
        run = json.loads((out / "run.json").read_text())
        rows = {row["stage"]: row for row in run["stages"]}
        assert run["config"]["profile"] == "mono_raco"
        assert run["config"]["intrinsics_fixed"]
        assert run["config"]["topk"] is None
        assert rows["matches"]["effective"]["frontend"]["max_keypoints"] == 4096
        assert rows["verification"]["stats"]["prior_gate_applied"] is False
        assert rows["closure"]["stats"]["bridge_rejections"] > 0
        assert not rows["closure"]["stats"]["net_changed"]
        assert rows["refine"]["status"] == "skipped"
        assert rows["final"]["status"] == "completed"
        assert rows["export"]["pose_updated"] is False
        for stage, params in solver.stage_config(mode).items():
            assert run["config"]["solver"][stage] == rows[stage]["effective"]["solver"] == list(params)
            if rows[stage]["status"] != "skipped":
                stats = rows[stage]["stats"]
                assert (
                    stats["loss"],
                    stats["loss_scale"],
                    stats["max_iterations"],
                    stats["function_tolerance"],
                ) == params
        for filename in ("matches.npz", "two_view.json", "fixed.npz"):
            assert sha(out / filename) == sha(fixed / filename)
        assert _target(_snapshot(out, "export")).keys() == (
            {(0, 1, 2), (3, 4, 5)} if two_cores else {(0, 1, 2)}
        )
        assert max(_check_model(out)) < 1e-6
        report = json.loads((out / "report.json").read_text())
        assert all(s["common"] == 0 for s in report["stages"])
    with pytest.raises(ValueError, match="Solver mismatch at full"):
        pipeline.run(
            _args(root, tmp_path / "bad", "--resume", tmp_path / "original", "--resume_after", "full")
        )
    assert not (tmp_path / "bad").exists()
    replay = tmp_path / "replay"
    monkeypatch.setattr(pipeline, "Reconstruction", _forbid)
    pipeline.run(_args(root, replay, "--report_only", tmp_path / "original"))
    assert (replay / "stages.csv").is_file()


def test_rank_failure_keeps_diagnostic_and_does_not_publish_model(tmp_path, monkeypatch):
    root, out = tmp_path / "input", tmp_path / "broken"
    monkeypatch.setattr(matching, "extract", _scene(root, True))
    solve = pipeline.Reconstruction.solve

    def coincident(self, name):
        if name == "gp":
            self.C = np.zeros_like(self.C)
        return solve(self, name)

    monkeypatch.setattr(pipeline.Reconstruction, "solve", coincident)
    with pytest.raises(solver.ObservabilityError, match="baseline"):
        pipeline.run(_args(root, out, "--features", "superpoint"))
    assert not out.exists()
    (diagnostic,) = tmp_path.glob("broken.failed-*.json")
    data = json.loads(diagnostic.read_text())
    assert data["status"] == "failed" and data["stage"] == "gp"
    assert data["error_type"] == "ObservabilityError"
    assert data["effective"]["solver"] == ["huber", 0.1, 100, 1e-5]
    assert data["completed"][-1] == "prefilter"

"""Streaming all pairs, partial trajectories and degenerate Sim(3) alignment."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from run_ba import parse_args
from utils import metrics
from utils.global_v2 import pipeline, report
from utils.global_v2.scene import sha


def _poses(n=4):
    names = [chr(ord("a") + i) for i in range(n)]
    views = [dict(sensor_id="s", device_id="d", timestamp=i) for i in range(n)]
    R = np.tile(np.eye(3), (n, 1, 1))
    C = np.random.default_rng(7).normal(size=(n, 3))
    return names, views, R, C, dict(zip(names, zip(R.copy(), C.copy())))


def test_streamed_errors_match_directed_source_order_with_zero_baselines():
    n = 180
    names, views, R, C, gt = _poses(n)
    C[1] = C[0]
    gt[names[4]] = gt[names[5]]
    R[:] = Rotation.random(n, random_state=41).as_matrix()
    rg, cg = (np.stack(x) for x in zip(*gt.values()))

    def ext(r, c):
        return np.concatenate((r, -r @ c[..., None]), axis=2)

    p, g = ext(R, C), ext(rg, cg)
    i, j = np.where(~np.eye(n, dtype=bool))
    rp, tp = metrics.relative(p, i, j)
    rr, tr = metrics.relative(g, i, j)
    r = metrics.angle_deg(rp @ rr.transpose(0, 2, 1))
    mask = (np.linalg.norm(tp, axis=1) > 1e-12) & (np.linalg.norm(tr, axis=1) > 1e-12)
    t = np.degrees(np.arctan2(np.linalg.norm(np.cross(tp, tr), axis=1), (tp * tr).sum(1)))[mask]
    ar, at, am = metrics.compute_metrics(p, g, return_mask=True)
    np.testing.assert_array_equal(am, mask)
    np.testing.assert_allclose(ar, r)
    np.testing.assert_allclose(at, t)
    order = []
    for indices, re, te, valid in metrics.iter_metric_blocks(
        p, g, source_block=13, target_block=17
    ):
        assert len(indices) <= 13 * 17
        order.extend(indices)
        np.testing.assert_allclose(re, ar[indices])
        np.testing.assert_array_equal(valid, mask[indices])
    np.testing.assert_array_equal(np.sort(order), np.arange(len(r)))

    stats, _, _ = report.evaluate(names, views, R, C, gt, memory_mb=1)
    assert stats["metric_source_block"] < 32 and stats["metric_target_block"] < n
    assert stats["estimated_peak_bytes"] <= 2**20
    assert stats["zero_baselines"] == 4
    assert stats["rre_count"] == n * (n - 1)
    assert stats["rte_count"] == len(t)
    np.testing.assert_allclose([stats["rre_deg"], stats["rte_deg"]], [r.mean(), t.mean()])


def test_report_only_budget_applied_before_scoring(tmp_path, monkeypatch):
    src, dest = tmp_path / "input", tmp_path / "report"
    src.mkdir()
    names, views, R, C, gt = _poses()
    np.savez(src / "pose.npz", Rc=R, Cc=C)
    stage = dict(
        stage="full",
        file="pose.npz",
        sha256=sha(src / "pose.npz"),
        pose_source="full",
        support=[5] * 4,
        status_by_view=["optimized"] * 4,
    )
    (src / "run.json").write_text(
        json.dumps(
            dict(
                names=names,
                views=views,
                units="model",
                ids=list(range(4)),
                camera_ids=[1] * 4,
                stages=[stage],
            )
        )
    )

    def never(*args, **kwargs):
        pytest.fail("No inference, solver or GT loading before report budget check")

    monkeypatch.setattr(report, "references", never)
    monkeypatch.setattr(pipeline, "Reconstruction", never)
    args = parse_args(
        [
            "--pipeline",
            "global_v2",
            "--report_only",
            str(src),
            "--no_gt",
            "--output",
            str(dest),
            "--memory_mb",
            "1",
        ]
    )
    with pytest.raises(MemoryError, match="--memory_mb"):
        pipeline.run(args)
    assert not dest.exists()
    with pytest.raises(MemoryError, match="--memory_mb"):
        report.evaluate(names, views, R, C, gt, memory_mb=0.01)


@pytest.mark.parametrize("missing", ["time", "gt", "no_provable_order", "invalid_time"])
def test_adjacency_preserves_known_frame_order_without_bridging_gaps(missing):
    names, views, R, C, gt = _poses()
    if missing == "gt":
        del gt["b"]
    else:
        views[1].pop("timestamp")
        if missing == "invalid_time":
            views[1]["timestamp"] = np.nan
        if missing != "no_provable_order":
            for i, v in enumerate(views):
                v["frame_index"] = i
            # Prediction rows need not be in physical frame order.
            order = [2, 0, 3, 1]
            names = [names[i] for i in order]
            views = [views[i] for i in order]
            R, C = R[order], C[order]
    stats, _, adj = report.evaluate(names, views, R, C, gt)
    if missing == "no_provable_order":
        assert not adj and stats["temporal_status"] == "not evaluable"
        assert stats["temporal_ambiguous_streams"] == 1
    else:
        assert [(a["first"], a["second"]) for a in adj] == [("c", "d")]


def test_duplicate_time_and_sensor_or_device_boundaries():
    names, views, R, C, gt = _poses(8)
    views[1]["timestamp"] = 2
    for i in [5, 6]:
        views[i]["device_id"] = "other"
    views[7]["sensor_id"] = "second"
    _, _, adj = report.evaluate(names, views, R, C, gt)
    assert [(a["first"], a["second"]) for a in adj] == [("d", "e"), ("f", "g")]


@pytest.mark.parametrize("mode", ["source_constant", "target_constant", "orthogonal", "nan", "inf"])
def test_invalid_alignment_cannot_claim_zero_scale_or_global_pose_accuracy(mode):
    names, views, R, C, _ = _poses()
    C[:] = 0.0
    C[:, 0] = [0, 1, 0, 1]
    cg = C.copy()
    if mode == "source_constant":
        C[:] = 0
    elif mode == "target_constant":
        cg[:] = 0
    elif mode == "orthogonal":
        cg[:, 0] = [0, 0, 1, 1]
    elif mode == "nan":
        cg[0, 0] = np.nan
    else:
        C[0, 0] = np.inf
    with pytest.raises(ValueError):
        metrics.similarity(C, cg)
    gt = dict(zip(names, zip(R, cg)))
    out, details, adj = report.evaluate(names, views, R, C, gt)
    assert out["evaluation"] != "ok" and not details
    assert not {"sim3_ate", "scale", "rotation_p90_deg"}.intersection(out)
    if mode == "orthogonal":
        assert out["rre_count"] == 12 and out["zero_baselines"] == 8
        assert len(adj) == 3 and "translation" not in adj[0]


def test_collinear_support_keeps_ate_and_relative_errors_without_absolute_rotation():
    names, views, R, C, _ = _poses()
    C[:] = 0.0
    C[:, 0] = np.arange(len(C))
    cg = 2.7 * C + [0, 1, 0]
    gt = dict(zip(names, zip(R, cg)))
    R[:] = Rotation.from_euler("x", 54, degrees=True).as_matrix()
    out, details, adj = report.evaluate(names, views, R, C, gt)
    assert out["evaluation"] == "global rotation unobservable"
    assert not out["global_rotation_observable"] and out["covariance_rank"] == 1
    assert not {"rotation_median_deg", "rotation_p90_deg"}.intersection(out)
    assert all("rotation_deg" not in row for row in details.values())
    np.testing.assert_allclose(out["scale"], 2.7)
    np.testing.assert_allclose(out["sim3_ate"], 0, atol=1e-12)
    assert out["se3_ate"] > 0
    assert len(adj) == 3 and out["rre_count"] == 12
    np.testing.assert_allclose(out["translation_rpe_rmse"], 0, atol=1e-12)


def test_cumulative_comparison_handles_unobservable_global_rotation(tmp_path, monkeypatch):
    import compare_global

    names, views, R, C, _ = _poses()
    C[:] = 0
    C[:, 0] = np.arange(len(names))
    gt = dict(zip(names, zip(R, C)))
    monkeypatch.setattr(report, "references", lambda root: gt)
    (tmp_path / "images.bin").touch()
    compare_global._evaluate(
        dict(names=names, views=views),
        {"result": (gt, {})},
        tmp_path,
        tmp_path,
        {},
        memory_mb=1,
    )
    row = json.loads((tmp_path / "comparison.json").read_text())["stages"][0]
    assert row["evaluation"] == "global rotation unobservable"
    assert row["estimated_peak_bytes"] <= 2**20
    assert row["sim3_ate"] == 0 and "rotation_median_deg" not in row


def test_legacy_export_skips_ate_for_degenerate_reference(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    import run_ba

    ref = tmp_path / "sparse" / "1"
    ref.mkdir(parents=True)
    (ref / "images.bin").touch()
    images = {
        i: SimpleNamespace(name=str(i), qvec=np.array([1.0, 0, 0, 0]), tvec=np.zeros(3))
        for i in range(3)
    }
    monkeypatch.setattr(run_ba.colmap_utils, "read_model", lambda *a, **k: ({}, images, {}))
    ext = np.tile(np.eye(4)[:3], (3, 1, 1))
    ext[:, 0, 3] = [0, 1, 2]
    assert run_ba.evaluate_ate(tmp_path, ext, ["0", "1", "2"], tmp_path) is None
    assert "Skipping ATE evaluation" in capsys.readouterr().out

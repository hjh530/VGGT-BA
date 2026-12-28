"""Six calibrated cameras, a verified epipolar outlier and two independent cycles."""

import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from run_ba import parse_args
from utils import colmap
from utils.global_v2 import matching, model, pipeline
from utils.global_v2.scene import sha


C = np.array(
    [[-0.55, 0, 0], [0.35, 0, 0], [0.05, 0.3, 0], [-0.42, 0.15, 0], [0.44, 0, 0], [0.09, -0.27, 0]],
    float,
)
A, B = np.array([[0.0, 0.0, 4.0], [0.04, 0.0, 4.0]])
K = np.array([[450.0, 0.0, 300.0], [0.0, 450.0, 256.0], [0.0, 0.0, 1.0]])


def _scene(root, two_cores, positive=False, *, noisy=False):
    """Only the neural feature extractor is synthetic. Verify all pairs normally."""
    background = np.random.default_rng(100).uniform([-0.92, -0.89, 3.7], [0.97, 0.85, 7.0], (80, 3))
    if two_cores:
        background = np.vstack([background, [0.55, 0.41, 8.0]])
    folder = root / "images"
    folder.mkdir(parents=True)
    names = [(f"air-{i}" if i < 3 else f"Terr_{i}") + ".png" for i in range(6)]
    depth = np.full((6, 512, 600), 5.0, np.float32)
    kp, views, gt = [], [], {}
    for i, name in enumerate(names):
        Image.new("RGB", (600, 512)).save(folder / name)
        camera = np.vstack([A if i < 3 or positive else B, background]) - C[i]
        uv = (camera @ K.T)[:, :2] / camera[:, 2:]
        if noisy and i == 4:
            uv[0] += [4.8, 1.2]
        x, y = np.floor(uv).astype(int).T
        depth[i, y, x] = camera[:, 2]
        kp.append(uv)
        iid = i + 11
        views.append(dict(name=name, view_id=iid, camera_id=1, sensor_id="main", timestamp=i))
        gt[iid] = colmap.Image(
            iid, colmap.rotmat2qvec(np.eye(3)), -C[i], 1, name, np.empty((0, 2)), np.empty(0, int)
        )
    gt_dir = root / "sparse/1"
    gt_dir.mkdir(parents=True)
    colmap.write_images_binary(gt, str(gt_dir / "images.bin"))
    (root / "manifest.json").write_text(json.dumps(dict(views=views)))
    np.savez(
        root / "predictions.npz",
        depth=depth[None, ..., None],
        depth_conf=np.ones_like(depth)[None],
        image_names=names,
        extrinsics=np.concatenate((np.tile(np.eye(3), (6, 1, 1)), -C[..., None]), axis=2)[None],
        intrinsics=np.tile(K, (1, 6, 1, 1)),
    )

    def extract(s, pairs, name):
        assert len(pairs) == 15 and name == "superpoint"
        s.kp = [k.copy() for k in kp]
        matches = {}
        for i, j in pairs:
            inner = i // 3 == j // 3
            first = 0 if inner or (i, j) == (0, 4) or (positive and (i, j) == (2, 5)) else 1
            ids = np.arange(first, 82 if inner and two_cores else 81)
            matches[i, j] = np.c_[ids, ids, np.ones(len(ids))].astype(np.float32)
        return matches, [np.ones(len(k), bool) for k in kp], dict(device="synthetic_cpu")

    return extract


def _run(root, out, *options):
    args = parse_args(
        [
            "--scene",
            str(root),
            "--manifest",
            str(root / "manifest.json"),
            "--pipeline",
            "global_v2",
            "--pair_mode",
            "prior",
            "--prior_distance",
            "10",
            "--confidence",
            "probability",
            "--output",
            str(out),
            *map(str, options),
        ]
    )
    pipeline.run(args)


def _read(path):
    return json.loads(path.read_text())


def _snapshot(out, stage):
    with np.load(out / f"{stage}.npz", allow_pickle=False) as data:
        return dict(data)


def _target(state):
    """Map each track using feature zero to its view rows and point index."""
    result = {}
    for index, obs in enumerate(np.split(state["observations"], state["ends"][:-1])):
        if (obs[:, 1] == 0).any():
            assert (obs[:, 1] == 0).all()
            key = tuple(sorted(map(int, obs[:, 0])))
            assert key not in result
            result[key] = index
    return result


def _freeze_first(two_cores, positive):
    """Make the two first inputs explicit, regardless of P98 bucket policy."""
    step = pipeline.Reconstruction.step

    def freeze(runner, name):
        stats = step(runner, name)
        if name != "first":
            return stats
        # A valid two-edge cycle is already one point in initial construction.
        # Split it here to exercise actual Complete/Merge on identical geometry.
        # In the negative case retain A alone or both original tracks.
        assert not runner.banned
        tracks, xyz = [], []
        for t, x in zip(runner.tracks, runner.X):
            if t[0][1] != 0:
                tracks.append(t)
                xyz.append(x)
                continue
            assert all(f == 0 for _, f in t)
            for half in range(1 + int(two_cores)):
                part = [(v, f) for v, f in t if v // 3 == half]
                if part:
                    assert len(part) == 3
                    tracks.append(part)
                    xyz.append(x)
        runner.X, runner.tracks = np.asarray(xyz), tracks
        runner.core = {obs for t in tracks for obs in t}
        assert len([t for t in tracks if t[0][1] == 0]) == 1 + int(two_cores)
        stats.update(
            tracks=len(tracks),
            observations=len(runner.core),
            fixture=dict(two_cores=two_cores, cross_edges=2 if positive else 1),
        )
        return stats

    return patch.object(pipeline.Reconstruction, "step", freeze)


def _check_model(out):
    """Recover every stable feature via its actual COLMAP observation reference."""
    state = _snapshot(out, "export")
    cameras, images, points = model.read_checked(out)
    ids = _read(out / "run.json")["ids"]
    np.testing.assert_array_equal(cameras[1].params, [450, 450, 300, 256])
    assert set(ids) == set(images)
    for i, iid in enumerate(ids):
        np.testing.assert_allclose(images[iid].qvec2rotmat(), state["Rc"][i], atol=1e-10)
        np.testing.assert_allclose(images[iid].tvec, -state["Rc"][i] @ state["Cc"][i], atol=1e-10)
    with np.load(out / "matches.npz") as data:
        kp = np.split(data["xy"], data["kp_end"][:-1])
    assert len(points) == len(state["X"])
    for index, obs in enumerate(np.split(state["observations"], state["ends"][:-1])):
        pt = points[index + 1]
        np.testing.assert_allclose(pt.xyz, state["X"][index], atol=1e-10)
        refs = {int(i): int(f) for i, f in zip(pt.image_ids, pt.point2D_idxs)}
        assert set(refs) == {ids[v] for v, f in obs}
        for v, f in obs:
            iid = ids[v]
            image, idx = images[iid], refs[iid]
            assert image.point3D_ids[idx] == index + 1
            np.testing.assert_array_equal(image.xys[idx], kp[v][f])
    return [float(points[i + 1].error) for i in _target(state).values()]


def _assert_same_export(out, expected):
    left, right = _snapshot(out, "export"), _snapshot(expected, "export")
    for name in ("observations", "ends", "core", "banned"):
        np.testing.assert_array_equal(left[name], right[name])
    for name in ("R", "C", "Rc", "Cc", "X"):
        np.testing.assert_allclose(left[name], right[name], atol=1e-10, rtol=1e-10)
    assert max(_check_model(out)) < 1e-6


def _compare(folder, two_cores, positive):
    root, continuous = folder / "input", folder / "continuous"
    with (
        patch.object(matching, "extract", _scene(root, two_cores, positive)),
        _freeze_first(two_cores, positive),
    ):
        _run(root, continuous)
    stages = {s["stage"]: s for s in _read(continuous / "run.json")["stages"]}
    stats = stages["closure"]["stats"]
    assert stats["net_changed"] == positive
    assert stats["core"] == stats["core_covered"]
    assert stats["duplicate_owners"] == stats["banned_reentry"] == 0
    assert stats["accepted"] == (3 if positive and not two_cores else 0)
    assert stats["merge_accepted"] == int(positive and two_cores)
    assert stats["merge_undone"] == int(not positive and two_cores)
    if not positive:
        assert stats["bridge_rejections"] > 0
        if not two_cores:
            assert stats["orphan_cycles"] > 0 and stats["rolled_back"] >= 3
    assert stages["refine"]["status"] == ("completed" if positive else "skipped")
    assert stages["final"]["status"] == "completed"
    measurements = _read(continuous / "two_view.json")
    # Assert on verification itself, so dropping the outlier upstream cannot pass.
    for i, j in [(0, 4), (2, 5)]:
        entry = next(e for e in measurements if (e["i"], e["j"]) == (i, j))
        assert entry["source"] == "visual"
        assert entry["verified"] == entry["matches"] == (81 if positive or i == 0 else 80)
    expected = {(0, 1, 2): A}
    if two_cores:
        expected[3, 4, 5] = A if positive else B
    united = {(0, 1, 2, 3, 4, 5): A}
    first = _snapshot(continuous, "first")
    for name in ["first", "complete", "closure", "refine", "final", "export"]:
        state = _snapshot(continuous, name)
        groups = _target(state)
        want = expected
        if name == "complete":
            # This state contains the *proposal*, including the wrong association.
            want = {(0, 1, 2, 3, 4, 5): (A + B) / 2 if two_cores and not positive else A}
        elif name != "first" and positive:
            want = united
        assert groups.keys() == want.keys()
        for key, value in want.items():
            np.testing.assert_allclose(state["X"][groups[key]], value, atol=1e-7)
        if name in ("complete", "closure"):
            for key in ("R", "C", "Rc", "Cc", "banned"):
                np.testing.assert_array_equal(state[key], first[key])
        if not positive and name != "complete":
            for key in ("X", "observations", "ends"):
                np.testing.assert_array_equal(state[key], first[key])
    assert max(_check_model(continuous)) < 1e-6

    # Reuse a single immutable first, with identical calibrated measurements,
    # even if the implementation/identity of older snapshots is incompatible.
    source = continuous
    previous = "first"
    for stage in ("first", "complete", "closure"):
        if stage != "first":
            stopped = folder / f"stop_{stage}"
            _run(
                root, stopped, "--resume", source, "--resume_after", previous, "--stop_after", stage
            )
            source = stopped
        previous = stage
        resumed = folder / f"from_{stage}"
        _run(root, resumed, "--resume", source, "--resume_after", stage)
        _assert_same_export(resumed, continuous)
        if stage == "complete":
            with pytest.raises(ValueError, match="association_policy"):
                _run(
                    root, folder / "mismatch", "--resume", source, "--association_policy", "legacy"
                )

    summary = {}
    for branch, options in [
        ("from_first", None),
        ("legacy", ("--association_policy", "legacy")),
        ("disabled", ("--no_completion",)),
    ]:
        out = folder / branch
        if options:
            _run(root, out, "--resume", continuous, "--resume_after", "first", *options)
        for filename in ("first.npz", "matches.npz", "two_view.json"):
            assert sha(out / filename) == sha(continuous / filename)
        result = _snapshot(out, "export")
        errors = _check_model(out)
        linked = branch != "disabled" and (branch == "legacy" or positive)
        assert _target(result).keys() == (united if linked else expected).keys()
        if linked and not positive:
            assert errors[0] > 1.0
        else:
            assert max(errors) < 1e-6
        report = _read(out / "report.json")
        last = report["stages"][-1]
        assert last["sim3_ate"] > 1e-4 if linked and not positive else last["sim3_ate"] < 1e-7
        summary[branch] = dict(
            first_sha256=sha(out / "first.npz"),
            target_views=list(_target(result)),
            target_px=errors,
            first_ate=next(s["sim3_ate"] for s in report["stages"] if s["stage"] == "first"),
            export=last,
            seconds=report["run"]["seconds"],
            closure=next(s["stats"] for s in report["run"]["stages"] if s["stage"] == "closure"),
        )
    return summary


@pytest.mark.parametrize("two_cores", [False, True], ids=["complete", "merge"])
@pytest.mark.parametrize("positive", [False, True], ids=["bridge", "cycle"])
def test_calibrated_associations_to_colmap(tmp_path, two_cores, positive):
    _compare(tmp_path, two_cores, positive)


@pytest.mark.parametrize("two_cores", [False, True], ids=["complete", "merge"])
def test_final_rechecks_cycle_after_pixel_rejection(tmp_path, two_cores):
    """A noisy bridge endpoint passes verification and closure but fails final."""
    root, out = tmp_path / "input", tmp_path / "out"
    with (
        patch.object(matching, "extract", _scene(root, two_cores, True, noisy=True)),
        _freeze_first(two_cores, True),
    ):
        _run(root, out)
    groups = _target(_snapshot(out, "refine"))
    assert groups.keys() == {(0, 1, 2, 3, 4, 5)}
    final = _snapshot(out, "final")
    assert _target(final).keys() == {(0, 1, 2)}
    assert _target(_snapshot(out, "export")) == _target(final)
    point = final["X"][_target(final)[0, 1, 2]]
    for stage in ("first", "refine"):
        previous = _snapshot(out, stage)
        assert np.linalg.norm(point - previous["X"][next(iter(_target(previous).values()))]) > 1e-3
    stats = next(s for s in _read(out / "run.json")["stages"] if s["stage"] == "final")["stats"]
    audit = stats["association_audit"]
    assert stats["direct_rejections"] == audit["broken"] == audit["refitted"] == 1
    assert audit["rejected_observations"] == 2
    assert max(_check_model(out)) < 0.1


def test_no_refine_keeps_accepted_cycle_and_still_runs_final(tmp_path):
    root, out = tmp_path / "input", tmp_path / "out"
    with patch.object(matching, "extract", _scene(root, False, True)), _freeze_first(False, True):
        _run(root, out, "--no_refine")
    stages = {s["stage"]: s for s in _read(out / "run.json")["stages"]}
    assert stages["closure"]["stats"]["accepted"] == 3
    assert stages["refine"]["stats"] == dict(skip="ablation", triggers=["closure"])
    assert stages["final"]["status"] == "completed"
    assert _target(_snapshot(out, "export")).keys() == {(0, 1, 2, 3, 4, 5)}
    assert max(_check_model(out)) < 1e-6


def test_incompatible_proposal_is_not_a_new_core(tmp_path):
    root, source = tmp_path / "input", tmp_path / "source"
    with patch.object(matching, "extract", _scene(root, True)), _freeze_first(True, False):
        _run(root, source, "--stop_after", "complete")
    assert len(_target(_snapshot(source, "first"))) == 2
    assert len(_target(_snapshot(source, "complete"))) == 1
    for stage, key in [
        ("first", "X"),
        ("first", "core"),
        ("first", "association_version"),
        ("complete", "view_ids"),
        ("complete", "association_stage"),
        ("complete", "X"),
        ("complete", "merge_witnesses"),
        ("complete", "C"),
        ("complete", "banned"),
        ("complete", "association_policy"),
        ("complete", "first_sha256"),
    ]:
        damaged = tmp_path / f"bad-{stage}-{key}"
        shutil.copytree(source, damaged)
        state = _snapshot(damaged, stage)
        if key in ("X", "C"):
            state[key][0] += 1.0
        elif key == "view_ids":
            state[key] = state[key][::-1]
        elif key == "banned":
            state[key] = np.array([[1, 0]], np.int32)
        elif key == "association_policy":
            state[key] = "legacy"
        else:
            del state[key]
        path = damaged / f"{stage}.npz"
        np.savez(path, **state)
        # Exercise the provenance check even if the individual file hashes match.
        meta = _read(damaged / "run.json")
        next(row for row in meta["stages"] if row["stage"] == stage)["sha256"] = sha(path)
        (damaged / "run.json").write_text(json.dumps(meta))
        failed = tmp_path / f"failed-{stage}-{key}"
        with pytest.raises(ValueError, match="first"):
            _run(root, failed, "--resume", damaged)
        assert not failed.exists()


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1])
    out.mkdir(parents=True)
    summaries = {}
    for case, pos in [("bridge", False), ("cycle", True)]:
        for kind, two in [("complete", False), ("merge", True)]:
            summaries[f"{case}_{kind}"] = _compare(out / case / kind, two, pos)
    (out / "summary.json").write_text(json.dumps(summaries, indent=2))

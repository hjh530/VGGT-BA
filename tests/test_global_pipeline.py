"""Full CPU geometry integration. Only the neural feature extractor is replaced."""

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation

from run_ba import parse_args
from utils import colmap
from utils.global_v2 import matching, model, pipeline
from utils.global_v2.scene import sha


def _scene(root, monkeypatch, *, empty=False):
    """Five calibrated views with deliberately unsorted image and camera IDs."""
    n = 2 if empty else 5
    names = ["air-4.png", "Terr_9.png", "air-0.png", "Terr_7.png", "air-2.png"][:n]
    ids = [40, 12, 111, 67, 9][:n]
    grid_K = np.array([[245.0, 0.0, 160.0], [0.0, 250.0, 120.0], [0.0, 0.0, 1.0]])
    truth = np.array(
        [[0.0, 0.0, 0.0], [0.45, 0.1, 0.0], [0.15, 0.7, 0.1], [-0.5, 0.25, -0.1], [-0.4, -0.35, 0.05]]
    )[:n]
    true_R = Rotation.from_euler("y", np.arange(n) - 1.0, degrees=True).as_matrix()
    R = true_R.copy()
    R[1] = Rotation.from_euler("x", 2.5, degrees=True).as_matrix() @ R[1]
    centers = truth.copy()
    centers[1] += [0.015, -0.02, 0.01]
    ext = np.concatenate((R, -R @ centers[..., None]), axis=2)
    # Non-coplanar world points with positive depth and identifiable tracks.
    count = 0 if empty else 90
    X = np.random.default_rng(141).uniform([-1.0, -0.85, 4.0], [1.0, 0.85, 7.0], (count, 3))
    folder = root / "images"
    folder.mkdir(parents=True)
    depth = np.full((n, 240, 320), 5.0, dtype=np.float32)
    views, keypoints, gt = [], [], {}
    for i, name in enumerate(names):
        scale = 2 + i % 2
        group = 100 * scale + 7
        Image.new("RGB", (320 * scale, 240 * scale)).save(folder / name)
        xyz = (X - truth[i]) @ true_R[i].T
        homogeneous = xyz @ grid_K.T
        uv = homogeneous[:, :2] / homogeneous[:, 2:]
        x, y = np.floor(uv).astype(int).T
        depth[i, y, x] = xyz[:, 2]
        keypoints.append(uv * scale)
        views.append(
            dict(name=name, view_id=ids[i], camera_id=group, sensor_id="main", timestamp=10.0 * i)
        )
        gt[ids[i]] = colmap.Image(
            ids[i],
            colmap.rotmat2qvec(true_R[i]),
            -true_R[i] @ truth[i],
            group,
            name,
            np.empty((0, 2)),
            np.empty(0, dtype=np.int64),
        )
    # Neither the manifest order nor a directory sort matches prediction order.
    (root / "manifest.json").write_text(json.dumps(dict(views=views[::-1])))
    np.savez(
        root / "predictions.npz",
        depth=depth[None, ..., None],
        depth_conf=np.ones_like(depth)[None],
        image_names=names,
        extrinsics=ext[None],
        intrinsics=np.tile(grid_K, (1, n, 1, 1)),
    )

    def extract(s, pairs, name):
        assert name == "superpoint" and s.names == names
        s.kp = [k.copy() for k in keypoints]
        mask = [np.ones(len(k), bool) for k in keypoints]
        fids = np.arange(count)
        rows = np.c_[fids, fids, np.linspace(0.95, 0.5, count)].astype(np.float32)
        # One intentionally empty candidate remains a pure rotation fallback.
        matches = {p: (rows[:0] if p == (0, 4) else rows.copy()) for p in pairs}
        return matches, mask, dict(device="synthetic_cpu")

    monkeypatch.setattr(matching, "extract", extract)
    return gt


def _run(root, out, *opts):
    parsed = parse_args(
        [
            "--pipeline",
            "global_v2",
            "--scene",
            str(root),
            "--manifest",
            str(root / "manifest.json"),
            "--pair_mode",
            "prior",
            "--prior_distance",
            "10",
            "--output",
            str(out),
            *map(str, opts),
        ]
    )
    return pipeline.run(parsed)


def _never(*args, **kwargs):
    pytest.fail("Unexpected inference, reconstruction or assessment of old output")


def _json(path):
    return json.loads(path.read_text())


def _csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_full_pipeline_without_gt_then_replay_report(tmp_path, monkeypatch):
    root, out = tmp_path / "input", tmp_path / "solved"
    gt = _scene(root, monkeypatch)
    _run(root, out, "--dense")
    cameras, images, points = model.read_checked(out)
    assert set(cameras) == {207, 307}
    assert set(images) == set(gt)
    assert all(image.name == gt[i].name for i, image in images.items())
    assert len(points) >= 75
    for scale in (2, 3):
        cam = cameras[100 * scale + 7]
        assert cam.model == "PINHOLE"
        np.testing.assert_allclose(cam.params, np.array([245.0, 250.0, 160.0, 120.0]) * scale)
    meta = _json(out / "run.json")
    assert meta["ids"] == list(gt)
    assert meta["dense"]["sparse_points"] == len(points)
    assert meta["dense"]["dense_samples"] > 0
    assert meta["dense"]["sparse_sha256"]["images.bin"] == sha(out / "images.bin")
    assert tuple(s["stage"] for s in meta["stages"]) == pipeline.STAGES
    by_name = {s["stage"]: s for s in meta["stages"]}
    assert by_name["verification"]["stats"]["zero_match"] == 1
    assert by_name["verification"]["stats"]["fallback"] == 1
    assert max(by_name["ra"]["stats"]["change_deg"]) > 1.0
    assert by_name["export"]["cross_air_ground"] >= 75
    assert by_name["relocation"]["status"] == "skipped"
    assert by_name["matches"]["file"] != "matches.npz"
    assert _json(out / "matches.json")["sha256"] == sha(out / "matches.npz")
    with (
        np.load(out / by_name["ra"]["file"]) as ra,
        np.load(out / by_name["prediction"]["file"]) as prediction,
    ):
        np.testing.assert_array_equal(ra["C"], prediction["C"])
    with np.load(out / by_name["fixed"]["file"]) as fixed, np.load(out / by_name["gp"]["file"]) as gp:
        np.testing.assert_array_equal(fixed["R"], gp["R"])
    if by_name["refine"]["status"] == "skipped":
        assert by_name["final"]["status"] == "completed"
        with (
            np.load(out / by_name["final"]["file"]) as final,
            np.load(out / by_name["full"]["file"]) as full,
        ):
            np.testing.assert_array_equal(full["C"], final["C"])
            np.testing.assert_array_equal(full["R"], final["R"])
    assert all(s["common"] == 0 for s in _json(out / "report.json")["stages"])
    assert not _csv(out / "adjacent.csv")
    original = {f.name: sha(f) for f in out.iterdir() if f.is_file()}

    # Construct references only after export. Reporting must not touch inputs.
    reference = tmp_path / "reference"
    reference.mkdir()
    colmap.write_images_binary(gt, str(reference / "images.bin"))
    monkeypatch.setattr(matching, "extract", _never)
    monkeypatch.setattr(pipeline, "Reconstruction", _never)
    replay = tmp_path / "replay"
    _run(root, replay, "--report_only", out, "--gt_model", reference)
    summary = _json(replay / "report.json")["stages"]
    assert all(s["common"] == len(gt) for s in summary)
    assert summary[-1]["sim3_ate"] < 1.0e-4
    assert len(_csv(replay / "views.csv")) == len(gt) * len(summary)
    assert len(_csv(replay / "adjacent.csv")) == (len(gt) - 1) * len(summary)
    assert {f.name: sha(f) for f in out.iterdir() if f.is_file()} == original


def test_cache_resume_and_integrity(tmp_path, monkeypatch):
    root = tmp_path / "input"
    _scene(root, monkeypatch)
    start, reused, restored = (tmp_path / p for p in ("start", "reused", "restored"))
    _run(root, start, "--stop_after", "prefilter")
    monkeypatch.setattr(matching, "extract", _never)
    _run(root, reused, "--match_cache", start, "--stop_after", "verification")
    assert sha(start / "matches.npz") == sha(reused / "matches.npz")
    assert sha(start / "two_view.json") == sha(reused / "two_view.json")
    monkeypatch.setattr(pipeline.rotation, "verify", _never)
    _run(root, restored, "--resume", start)
    prefilter = _json(start / "run.json")["stages"][-1]["file"]
    assert sha(restored / prefilter) == sha(start / prefilter)
    assert model.read_checked(restored)[2]

    # Two controls share the same frozen GP input and first full BA snapshot.
    for checkpoint, option, skipped in [
        ("prefilter", "--no_gp", "gp"),
        ("full", "--no_completion", "complete"),
    ]:
        branch = tmp_path / ("skip-" + skipped)
        _run(root, branch, "--resume", restored, "--resume_after", checkpoint, option)
        stages = {row["stage"]: row for row in _json(branch / "run.json")["stages"]}
        file = stages[checkpoint]["file"]
        assert sha(branch / file) == sha(restored / file)
        assert stages[skipped]["status"] == "skipped"
        assert stages["final"]["status"] == "completed"
        assert model.read_checked(branch)[2]

    # Damage private copies only. Failed replays must not publish partial output.
    for file, flag in [
        ("matches.npz", "--match_cache"),
        (prefilter, "--resume"),
        ("two_view.json", "--resume"),
    ]:
        damaged, failed = tmp_path / ("bad-" + file), tmp_path / ("failed-" + file)
        shutil.copytree(start, damaged)
        with (damaged / file).open("ab") as stream:
            stream.write(b"corrupt")
        with pytest.raises(ValueError, match="checksum"):
            _run(root, failed, flag, damaged)
        assert not failed.exists()


def test_empty_input_and_old_output_are_never_evaluated(tmp_path, monkeypatch):
    root, out = tmp_path / "input", tmp_path / "empty"
    _scene(root, monkeypatch, empty=True)
    cache = tmp_path / "empty-cache"
    _run(root, cache, "--stop_after", "matches")
    # Exercise the actual CLI exit status without ever starting a detector.
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "run_ba.py"),
        "--pipeline",
        "global_v2",
        "--scene",
        str(root),
        "--output",
        str(out),
        "--manifest",
        str(root / "manifest.json"),
        "--pair_mode",
        "prior",
        "--prior_distance",
        "10",
        "--match_cache",
        str(cache),
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=90, env=dict(os.environ, CUDA_VISIBLE_DEVICES="")
    )
    assert result.returncode != 0 and "visually usable" in result.stderr
    assert not out.exists()
    monkeypatch.setattr(pipeline, "report", _never)
    with pytest.raises(ValueError, match="visually usable"):
        _run(root, out)
    assert not out.exists()
    out.mkdir()
    old = out / "images.bin"
    old.write_bytes(b"existing output")
    monkeypatch.setattr(matching, "extract", _never)
    with pytest.raises(FileExistsError):
        _run(root, out)
    assert old.read_bytes() == b"existing output"
    assert not list(tmp_path.glob(".vggt-*"))

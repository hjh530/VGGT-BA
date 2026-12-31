"""Freeze depth-refinement inputs from a solved sparse model. No references used."""

from argparse import Namespace
import json
from pathlib import Path
import resource
import time

import numpy as np
from scipy.ndimage import maximum_filter, map_coordinates

from .. import dense, model
from ..scene import Scene, sha, transform


def sample(a, uv):
    return map_coordinates(
        a.astype(float, copy=False), uv[:, ::-1].T, order=1, mode="nearest"
    )


def smooth_region(z, valid):
    jump = np.zeros_like(valid)
    log_z = np.log(np.where(valid, z, 1.0))
    for dim in [0, 1]:
        a, b = [slice(None)] * 2, [slice(None)] * 2
        a[dim], b[dim] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        mask = valid[a] & valid[b] & (np.abs(log_z[a] - log_z[b]) > 0.08)
        jump[a] |= mask
        jump[b] |= mask
    return valid & ~maximum_filter(jump, size=5)


def geometry(scene, frames, points):
    """One candidate per true point observation in the selected subset."""
    data = []
    for row, frame in enumerate(frames):
        im, i = frame["image"], frame["index"]
        idx = np.flatnonzero(im.point3D_ids >= 0)
        ids = im.point3D_ids[idx]
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated landmark in an image")
        if (ids > 2**53).any():
            raise ValueError(
                "Point ID cannot be represented exactly in the anchor table"
            )
        xyz = np.array([points[x].xyz for x in ids])
        errors = np.array([points[x].error for x in ids], float).reshape(-1)
        camera = (xyz - frame["C"]) @ frame["R"].T
        z = camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = (camera @ frame["K"].T)[:, :2] / z[:, None]
        err = np.linalg.norm(uv - im.xys[idx], axis=1)
        keep = (
            (z > 0) & dense._inside(uv, scene.sizes[i]) & (errors <= 2.0) & (err <= 2.5)
        )
        grid = transform(scene.Ad[i], uv[keep]) - 0.5
        data.append(
            np.column_stack(
                (np.full(keep.sum(), row), grid, z[keep], err[keep], ids[keep])
            )
        )
    data = np.concatenate(data)
    data = data[np.argsort(data[:, 5], kind="stable")]
    centers = np.stack([f["C"] for f in frames])
    unique, starts, counts = np.unique(
        data[:, 5], return_index=True, return_counts=True
    )
    keep = np.zeros(len(data), bool)
    for pid, offset, count in zip(unique, starts, counts):
        if count < 4:
            continue
        sl = slice(offset, offset + count)
        rays = points[int(pid)].xyz - centers[data[sl, 0].astype(int)]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        cos = np.clip((rays @ rays.T).min(), -1.0, 1.0)
        if cos > np.cos(np.deg2rad(5)):
            continue
        w_geo = min(1.0, (1.0 - cos * cos) / np.sin(np.deg2rad(15)) ** 2)
        data[sl, 4] = np.maximum(0.05, 1 / (1 + (data[sl, 4] / 0.75) ** 2)) * w_geo
        keep[sl] = True
    candidates = data[keep]
    summary = dict(
        observations_after_reprojection=len(data),
        points_after_reprojection=len(unique),
        points_after_geometry=len(np.unique(candidates[:, 5])),
        observations_after_geometry=len(candidates),
    )
    return candidates, summary


def anchor_weights(candidates, frames, raw, valid, conf, *, base_z=None):
    rows, logs = [], []
    h, w = raw.shape[1:]
    for i, f in enumerate(frames):
        obs = candidates[candidates[:, 0] == i].copy()
        uv = obs[:, 1:3]
        depth = (
            raw[i].astype(float) * f["scale"]
            if base_z is None
            else base_z[i].astype(float)
        )
        base, p = sample(depth, uv), sample(conf[i], uv)
        ok = ((uv >= 0) & (uv <= [w - 1, h - 1])).all(1) & (
            sample(valid[i], uv) > 0.999
        )
        good_conf = ok & (p >= 0.5)
        good = good_conf & (sample(smooth_region(depth, valid[i]), uv) > 0.999)
        out = obs[good]
        m, b = None, None
        if len(out):
            delta = np.log(out[:, 3]) - np.log(base[good])
            m = float(np.median(delta))
            b = float(np.clip(3 * 1.4826 * np.median(np.abs(delta - m)), 0.05, 0.12))
            out[:, 4] *= p[good] * np.maximum(0, 1 - ((delta - m) / b) ** 2) ** 2
            out = out[out[:, 4] > 0]
        logs.append(
            dict(
                name=f["image"].name,
                image_id=int(f["image"].id),
                row=i,
                source_prediction_row=int(f["index"]),
                scale=f["scale"],
                scale_samples=f["report"]["scale_samples"],
                scale_inliers=f["report"]["scale_inliers"],
                geometry=len(obs),
                supported=int(ok.sum()),
                confident=int(good_conf.sum()),
                nonedge=int(good.sum()),
                anchors=len(out),
                median_log_ratio=m,
                tukey_width=b,
                weight=float(out[:, 4].sum()),
            )
        )
        rows.append(out)
    anchors = np.concatenate(rows)
    if not np.isfinite(anchors).all():
        raise ValueError("Non-finite SfM anchors")
    return anchors, logs


def _hashes(args):
    files = {f: args.model / f for f in ("cameras.bin", "images.bin", "points3D.bin")}
    files["predictions.npz"] = args.scene / "predictions.npz"
    if args.manifest:
        files["manifest"] = args.manifest
        for i, view in enumerate(
            json.loads(args.manifest.read_text()).get("views", [])
        ):
            if view.get("mask"):
                rel = Path(view["mask"])
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError("Mask must be relative to the scene")
                files[f"mask_{i}"] = args.scene / rel
    for path in (args.model / "run.json", args.scene / "prediction.json"):
        if path.is_file():
            files[path.name] = path
    return {k: sha(p) for k, p in files.items()}


def check_sources(args, summary):
    """Before publishing, check the input data still match the original snapshot."""
    if _hashes(args) != summary["hashes"]:
        raise ValueError("Depth refinement input files changed")


def _training_images(images, modulus):
    """Remove held-out tracks before scale fitting, neighbor counts and weighting."""
    if modulus is None:
        return images
    if modulus < 2:
        raise ValueError("Expected a holdout modulus of at least 2")
    selected = {}
    for iid, image in images.items():
        ids = image.point3D_ids.copy()
        ids[ids % modulus == 0] = -1
        selected[iid] = image._replace(point3D_ids=ids)
    return selected


def _initial_depth(scene, frames, points, raw, valid, K, fit_four):
    """Materialize the same calibrated float32 raster for training and export."""
    from . import four_param

    base_z = np.zeros_like(raw, dtype=np.float32)
    fits = []
    for row, frame in enumerate(frames):
        z = raw[row].astype(float) * frame["scale"]
        if fit_four:
            obs = four_param.observations(
                row, frame, scene, points, raw[row], valid[row]
            )
            z, info = four_param.solve(z, valid[row], K[row], obs)
            fits.append(info)
        base_z[row] = np.where(valid[row], z, 0)
    if not np.isfinite(base_z).all() or (base_z[valid] <= 0).any():
        raise ValueError("Invalid initial depth")
    return base_z, fits


def prepare(args):
    """Return dense arrays and provenance in prediction order, restricted to usable views.

    Anchors are (row, depth u, depth v, camera Z, weight, point ID). Coordinates
    use integer sample centers. Raw depth and its per-view scale are separate.
    """
    start = time.perf_counter()
    if args.neighbors < 1:
        raise ValueError("Expected at least one candidate neighbor")
    before = _hashes(args)
    run_file = args.model / "run.json"
    run = json.loads(run_file.read_text()) if run_file.is_file() else {}
    for name, expected in run.get("output_checksums", {}).items():
        if name in before and before[name] != expected:
            raise ValueError(f"Model checksum mismatch: {name}")
    for key, name in (
        ("predictions_sha256", "predictions.npz"),
        ("manifest_sha256", "manifest"),
    ):
        if run.get(key) and before.get(name) != run[key]:
            raise ValueError(f"Frozen input checksum mismatch: {name}")
    # Use the monocular loader's probability and mask handling. The sparse
    # model provides all projection and pose parameters for the selected views.
    config = Namespace(**vars(args))
    config.profile, config.features, config.intrinsics_model = (
        "mono_raco",
        "raco-dedode-loma-r",
        None,
    )
    config.score_scale = run.get("score_scale", 1.0)
    if (
        config.confidence == "auto"
        and run.get("profile") == "mono_raco"
        and run.get("confidence")
    ):
        config.confidence = run["confidence"]
    config.sp_res = 1600
    s = Scene(config)
    binary = sum(
        (args.model / k).stat().st_size
        for k in ("cameras.bin", "images.bin", "points3D.bin")
    )
    s.budget(
        s.base + 20 * binary + s.depth.size * 10 + 100 * s.depth[0].size,
        "frozen model and anchor arrays",
    )
    cams, images, points = model.read_checked(args.model)
    modulus = getattr(args, "holdout_mod", None)
    method = getattr(args, "method", None)
    fit_four = method == "four_param" or getattr(args, "four_param_init", False)
    training = _training_images(images, modulus)
    all_frames = dense._load_frames(s, cams, training, points)
    frames = sorted(
        [f for f in all_frames.values() if f["scale"] is not None],
        key=lambda f: f["index"],
    )
    if len(frames) < 2 or any(f["k"] != 0 for f in frames):
        raise ValueError(
            "Require at least two calibrated views and undistorted pinhole cameras"
        )
    index = [f["index"] for f in frames]
    rows = {int(f["image"].id): i for i, f in enumerate(frames)}
    names = [s.names[i] for i in index]
    native_K = np.stack([f["K"] for f in frames])
    if "names" in run:
        for key, values in (("K", native_K), ("A_depth", s.Ad[index])):
            if key in run:
                ref = dict(zip(run["names"], run[key]))
                if any(
                    name not in ref or not np.allclose(ref[name], value)
                    for name, value in zip(names, values)
                ):
                    raise ValueError(
                        f"{key} differs from original frozen run calibration"
                    )
    pred_info = args.scene / "prediction.json"
    if pred_info.is_file():
        meta = json.loads(pred_info.read_text())
        if "K_native_colmap" in meta:
            expected = np.asarray(meta["K_native_colmap"])
            if expected.shape == (len(s.names), 3, 3):
                expected = expected[index]
            if expected.shape not in ((3, 3), native_K.shape) or not np.allclose(
                native_K, expected
            ):
                raise ValueError("Prediction native K and solved K mismatch")
    K = s.Ad[index] @ native_K
    K[:, :2, 2] -= 0.5
    raw = s.depth[index]
    conf = s.conf[index] if s.conf is not None else np.ones_like(raw)
    valid = (raw > 0) & np.isfinite(raw) & np.isfinite(conf)
    for i, j in enumerate(index):
        mask = s.feature_masks[j]
        if mask is not None:
            y, x = np.indices(raw.shape[1:])
            u, v = (
                np.floor(transform(s.Ad_inv[j], np.stack([x, y], axis=-1) + 0.5))
                .astype(int)
                .transpose(2, 0, 1)
            )
            valid[i] &= mask[v.clip(0, mask.shape[0] - 1), u.clip(0, mask.shape[1] - 1)]
    raw[~valid] = 0
    conf[~valid] = 0
    edges = np.asarray(
        [
            (row, rows[n])
            for image_id, row in rows.items()
            for n in dense._neighbors(image_id, all_frames, points, args.neighbors)
        ],
        np.int64,
    ).reshape(-1, 2)
    candidates, summary = geometry(s, frames, points)
    base_z = None
    if fit_four or (modulus is not None and method in ("grid", "joint")):
        base_z, fits = _initial_depth(s, frames, points, raw, valid, K, fit_four)
    anchors, log = anchor_weights(candidates, frames, raw, valid, conf, base_z=base_z)
    if fit_four:
        for view, fit in zip(log, fits):
            view["four_param"] = fit
        summary.update(
            four_param_init=True,
            scale_fallbacks=sum(fit["status"] != "four_param" for fit in fits),
        )
    if modulus is not None:
        summary.update(
            holdout_mod=modulus,
            held_out_points=sum(pid % modulus == 0 for pid in points),
        )
    scales = np.array([f["scale"] for f in frames])
    image_names = {im.name for im in images.values()}
    summary.update(
        scene=str(args.scene),
        model=str(args.model),
        manifest=str(args.manifest) if args.manifest else None,
        hashes=before,
        units="m" if s.metric else "model",
        confidence=s.conf_mode,
        mapping=s.conf_mapping,
        views=log,
        input_views=len(s.names),
        registered=len(images),
        calibrated=len(frames),
        missing_names=[n for n in s.names if n not in names],
        unregistered_names=[n for n in s.names if n not in image_names],
        scale_rejected=[
            f["image"].name for f in all_frames.values() if f["scale"] is None
        ],
        sparse_points=len(points),
        sparse_observations=sum(len(p.image_ids) for p in points.values()),
        anchor_points=len(np.unique(anchors[:, 5])),
        anchors=len(anchors),
        edges=len(edges),
        scale_min=float(scales.min()),
        scale_max=float(scales.max()),
    )
    data = dict(
        names=np.asarray(names),
        raw=raw,
        scales=scales,
        valid=valid,
        conf=conf,
        K=K,
        R=np.stack([f["R"] for f in frames]),
        C=np.stack([f["C"] for f in frames]),
        Ad=s.Ad[index],
        wh=s.sizes[index],
        edges=edges,
        anchors=anchors,
    )
    if base_z is not None:
        data["base_z"] = base_z
    check_sources(args, summary)
    summary.update(
        seconds=time.perf_counter() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return data, summary

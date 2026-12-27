"""Read-only, neighbor-checked densification of a solved binary COLMAP model."""

import argparse
from collections import Counter
import json
from pathlib import Path
import resource
import tempfile
import time

import numpy as np
from PIL import Image

from utils import colmap
from .scene import Scene, calibration, project, sha, transform, undistort


_VERTEX = np.dtype(
    [
        ("xyz", "<f8", (3,)),
        ("rgb", "u1", (3,)),
        ("source_image_id", "<i4"),
        ("depth_x", "<i4"),
        ("depth_y", "<i4"),
        ("consistent_views", "<i4"),
    ]
)
_BLOCK = 32768


def _header(count):
    return (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {count:<20d}\n"
        "property double x\nproperty double y\nproperty double z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property int source_image_id\nproperty int depth_x\nproperty int depth_y\n"
        "property int consistent_views\nend_header\n"
    ).encode("ascii")


def _fit_scale(scene, index, image, points, R, center):
    """Robust multiplicative correction using camera Z at true sparse observations."""
    which = np.flatnonzero(np.asarray(image.point3D_ids) >= 0)
    ratios = []
    for start in range(0, len(which), _BLOCK):
        ids = which[start : start + _BLOCK]
        xyz = np.array([points[int(pid)].xyz for pid in image.point3D_ids[ids]])
        model_z = (xyz - center) @ R[2]
        z, _ = scene.depth_samples(index, image.xys[ids])
        valid = (model_z > 0) & (z > 0) & np.isfinite(model_z) & np.isfinite(z)
        ratios.append(np.log(model_z[valid]) - np.log(z[valid]))
    values = np.concatenate(ratios) if ratios else np.empty(0)
    if len(values) < 3:
        return None, len(values), 0
    median = np.median(values)
    diff = np.abs(values - median)
    inliers = diff <= max(0.03, 3.5 * 1.4826 * np.median(diff))
    n = int(inliers.sum())
    if n < 3:
        return None, len(values), n
    scale = float(np.exp(np.median(values[inliers])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid depth scale for {image.name}")
    return scale, len(values), n


def _neighbors(i, frames, points, limit):
    """Count shared sparse landmarks per source without a dense view-view matrix."""
    src = frames[i]
    shared = Counter()
    for pid in src["image"].point3D_ids:
        if pid >= 0:
            shared.update(points[int(pid)].image_ids)
    result = []
    for other in sorted(shared, key=lambda j: (-shared[j], j)):
        if other == i or other not in frames:
            continue
        target = frames[other]
        if target["scale"] is None or np.linalg.norm(target["C"] - src["C"]) <= 1e-12:
            continue
        result.append(int(other))
        if len(result) == limit:
            break
    return result


def _inside(uv, size):
    return np.all((uv >= 0) & (uv < size), axis=1)


def _consistency(scene, neighbors, X, tolerance, stats):
    """Count supporting samples. Occluded projections carry no vote.

    A predicted surface in front of the observed surface contradicts free
    space. One such observation rejects the sample, even with support elsewhere.
    """
    support = np.zeros(len(X), dtype=np.int32)
    veto = np.zeros(len(X), dtype=bool)
    for frame in neighbors:
        j = frame["index"]
        xyz = (X - frame["C"]) @ frame["R"].T
        ids = np.flatnonzero(xyz[:, 2] > 0)
        if not len(ids):
            continue
        uv = project(frame["K"], frame["k"], xyz[ids])
        visible = _inside(uv, scene.sizes[j])
        ids = ids[visible]
        if not len(ids):
            continue
        z, _ = scene.depth_samples(j, uv[visible])
        z *= frame["scale"]
        valid = np.isfinite(z) & (z > 0)
        ids = ids[valid]
        delta = xyz[ids, 2] / z[valid] - 1.0
        support[ids[np.abs(delta) <= tolerance]] += 1
        veto[ids[delta < -tolerance]] = True
        stats["valid_projections"] += len(ids)
        stats["occluded_projections"] += int((delta > tolerance).sum())
        stats["free_space_conflicts"] += int((delta < -tolerance).sum())
    return support, (support > 0) & ~veto


def _append_view(stream, scene, src, neighbors, stride, tolerance, stats):
    i = src["index"]
    height, width = scene.depth.shape[1:]
    nx, ny = (width + stride - 1) // stride, (height + stride - 1) // stride
    with Image.open(scene.paths[i]) as im:
        rgb = np.asarray(im.convert("RGB"))
    for start in range(0, nx * ny, _BLOCK):
        index = np.arange(start, min(start + _BLOCK, nx * ny))
        grid = np.column_stack((index % nx, index // nx)) * stride
        # A_depth maps pixel *edges*. The first depth sample center is (.5,.5).
        native = transform(scene.Ad_inv[i], grid + 0.5)
        valid = _inside(native, scene.sizes[i])
        grid, native = grid[valid], native[valid]
        z, _ = scene.depth_samples(i, native)
        z *= src["scale"]
        good = (z > 0) & np.isfinite(z)
        if not good.any():
            continue
        native, grid = native[good], grid[good]
        rays = undistort(src["K"], src["k"], native)
        X = (rays * (z[good, None] / rays[:, 2:])) @ src["R"] + src["C"]
        stats["valid_source_samples"] += len(X)
        support, keep = _consistency(scene, neighbors, X, tolerance, stats)
        if not keep.any():
            continue
        rec = np.empty(int(keep.sum()), dtype=_VERTEX)
        rec["xyz"] = X[keep]
        if not np.isfinite(rec["xyz"]).all():
            raise ValueError("Non-finite world coordinate in output cloud")
        x, y = np.floor(native[keep]).astype(int).T
        rec["rgb"] = rgb[y, x]
        rec["source_image_id"] = src["image"].id
        rec["depth_x"], rec["depth_y"] = grid[keep].T
        rec["consistent_views"] = support[keep]
        stream.write(rec.tobytes())
        stats["written"] += len(rec)


def _load_frames(scene, cameras, images, points):
    name_to_index = {name: i for i, name in enumerate(scene.names)}
    frames = {}
    for image_id, image in images.items():
        if image.name not in name_to_index:
            raise ValueError(f"Sparse view missing from predictions: {image.name}")
        i = name_to_index[image.name]
        camera = cameras[image.camera_id]
        if tuple(scene.sizes[i]) != (camera.width, camera.height):
            raise ValueError(f"Native image size mismatch for {image.name}")
        K, k = calibration(camera)
        R = colmap.qvec2rotmat(np.asarray(image.qvec))
        C = -(R.T @ image.tvec)
        scale, total, retained = _fit_scale(scene, i, image, points, R, C)
        report = dict(
            name=image.name,
            image_id=int(image_id),
            camera_id=int(image.camera_id),
            depth_scale=scale,
            scale_samples=total,
            scale_inliers=retained,
            valid_source_samples=0,
            valid_projections=0,
            occluded_projections=0,
            free_space_conflicts=0,
            written=0,
        )
        frames[image_id] = dict(image=image, index=i, K=K, k=k, R=R, C=C, scale=scale, report=report)
    return frames


def densify(scene, sparse_model, out, *, stride=4, neighbors=5, relative_tol=0.05):
    """Publish a separate PLY; never append single-view samples to sparse tracks."""
    from .model import read_checked

    started = time.perf_counter()
    out, model = Path(out), Path(sparse_model)
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise FileExistsError(f"Dense output must be new or empty: {out}")
    if min(stride, neighbors) < 1 or not 0 < relative_tol < 1:
        raise ValueError("Expected positive stride and neighbors, 0 < relative_tol < 1")
    files = [model / name for name in ("cameras.bin", "images.bin", "points3D.bin")]
    # Python point objects, dictionaries and two-way references dominate the
    # binary payload. Only one native RGB image and one depth block are live.
    estimate = (
        scene.base
        + 20 * sum(p.stat().st_size for p in files)
        + 16 * int(np.prod(scene.sizes, axis=1).max())
        + 1024 * _BLOCK
    )
    scene.budget(estimate, "sparse read-back and dense blocks")
    digests = {p.name: sha(p) for p in files}
    cams, images, points = read_checked(model)
    frames = _load_frames(scene, cams, images, points)
    if sum(f["scale"] is not None for f in frames.values()) < 2:
        raise ValueError("Need two sparse views with at least three depth-scale inliers each")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".densify-", dir=out.parent) as tmp:
        dest = Path(tmp) / "cloud"
        dest.mkdir()
        cloud = dest / "dense.ply"
        count = 0
        with cloud.open("wb") as f:
            f.write(_header(0))
            for key in sorted(frames):
                src = frames[key]
                view = src["report"]
                if src["scale"] is None:
                    view["skipped"] = "insufficient_scale_support"
                    continue
                adjacent = _neighbors(key, frames, points, neighbors)
                view["neighbors"] = adjacent
                if not adjacent:
                    view["skipped"] = "no_covisible_nonzero_baseline"
                    continue
                _append_view(f, scene, src, [frames[j] for j in adjacent], stride, relative_tol, view)
                count += view["written"]
            if not count:
                raise ValueError("No dense samples passed neighboring-view verification")
            f.seek(0)
            f.write(_header(count))
        header = _header(count)
        with cloud.open("rb") as f:
            if (
                f.read(len(header)) != header
                or cloud.stat().st_size != len(header) + count * _VERTEX.itemsize
            ):
                raise IOError("Invalid dense PLY header or payload length")
        if digests != {p.name: sha(p) for p in files}:
            raise RuntimeError("Sparse input changed while densifying")
        stats = dict(
            sparse_sha256=digests,
            dense_sha256=sha(cloud),
            source="verified_sparse_model",
            stride=stride,
            neighbors=neighbors,
            relative_tol=relative_tol,
            units="m" if scene.metric else "model",
            sparse_points=len(points),
            dense_samples=count,
            sparse_views=len(frames),
            input_views=len(scene.names),
            views=[frames[k]["report"] for k in sorted(frames)],
            estimated_bytes=estimate,
            elapsed_s=time.perf_counter() - started,
            process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu_peak_bytes=None,
        )
        (dest / "dense.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        dest.rename(out)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--sparse_model", required=True, help="Solved COLMAP binary model")
    parser.add_argument("--output", required=True, help="Separate empty output directory")
    parser.add_argument("--manifest", help="Pixel transforms and units, as for global_v2")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--relative_tol", type=float, default=0.05)
    parser.add_argument("--memory_mb", type=int, default=8192)
    parser.set_defaults(confidence="none", score_scale=1.0, sp_res=1600)
    args = parser.parse_args(argv)
    # A fixed rig manifest requires explicit calibration. The postprocessor
    # always reads poses and camera parameters from the exported model itself.
    meta = json.loads(Path(args.manifest).read_text()) if args.manifest else {}
    args.intrinsics_model = args.sparse_model if "rig" in meta else None
    stats = densify(
        Scene(args),
        args.sparse_model,
        args.output,
        stride=args.stride,
        neighbors=args.neighbors,
        relative_tol=args.relative_tol,
    )
    print(f"Wrote {stats['dense_samples']} neighbor-verified samples to {args.output}/dense.ply")


if __name__ == "__main__":
    main()

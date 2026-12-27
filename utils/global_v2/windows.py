"""Stitch overlapping predictions without inference or ground truth.

Each S_i maps points in window i to the first window. Directed edge S_ij
maps j to i and is estimated only on shared, identically sampled image grids.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import tempfile
from time import perf_counter
import zipfile

import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from utils.metrics import similarity
from .scene import check_rotation, sha


@dataclass
class Sim3:
    s: float
    Q: np.ndarray
    t: np.ndarray

    def __call__(self, x):
        return self.s * (x @ self.Q.T) + self.t

    def compose(self, other):
        return Sim3(self.s * other.s, self.Q @ other.Q, self(other.t))

    def inverse(self):
        return Sim3(1 / self.s, self.Q.T, -(self.Q.T @ self.t) / self.s)

    def as_dict(self):
        return dict(scale=float(self.s), Q=self.Q.tolist(), t=self.t.tolist())


@dataclass
class _Window:
    names: list
    depth: np.ndarray
    confidence: np.ndarray
    valid: np.ndarray
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray


def _load(path, min_conf):
    with np.load(path, allow_pickle=False) as data:
        names = list(map(str, data["image_names"]))
        count = len(names)
        if not count or len(set(names)) != count or any(not name for name in names):
            raise ValueError(f"Window {path} needs unique names")
        ext = data["extrinsics"][0].astype(float)
        K = data["intrinsics"][0].astype(float)
        z = data["depth"]
        if (
            z.ndim != 5
            or z.shape[:2] != (1, count)
            or z.shape[-1] != 1
            or K.shape != (count, 3, 3)
            or ext.shape != (count, 3, 4)
            or not np.isfinite(K).all()
            or not np.isfinite(ext).all()
            or np.any(K[:, [0, 1], [0, 1]] <= 0)
            or not np.allclose(K[:, 2], [0, 0, 1])
            or np.any(K[:, [0, 1], [1, 0]])
        ):
            raise ValueError(f"Invalid window arrays or calibration in {path}")
        z = z[0, ..., 0]
        valid = np.isfinite(z) & (z > 0)
        confidence = data["depth_conf"][0] if "depth_conf" in data else None
        if confidence is not None:
            if confidence.shape != z.shape:
                raise ValueError("depth_conf shape does not match depths")
            valid &= np.isfinite(confidence)
            if min_conf is not None:
                valid &= confidence >= min_conf
        elif min_conf is not None:
            raise ValueError("--min_conf requires depth_conf")
        if "valid_mask" in data:
            mask = data["valid_mask"]
            if mask.shape != (1,) + z.shape or mask.dtype != np.bool_:
                raise ValueError("valid_mask must be Boolean [1,N,H,W]")
            valid &= mask[0]
    R = check_rotation(ext[:, :3, :3])
    C = -(R.transpose(0, 2, 1) @ ext[:, :3, 3:])[..., 0]
    return _Window(names, z, confidence, valid, K, R, C)


def _points(window, i, index):
    y, x = np.unravel_index(index, window.depth.shape[1:])
    uv1 = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x))))
    q = uv1 @ np.linalg.inv(window.K[i]).T
    z = window.depth[i, y, x]
    xyz = q * (z / q[:, 2])[:, None]
    return xyz @ window.R[i] + window.C[i], z


def _sample(a, b, names, rng, per_image):
    # Sample only after applying both validity masks. Sampling first biases
    # overlap counts when the valid region is sparse or near an image edge.
    pa, pb, depths, support = [], [], [], []
    if a.depth.shape[1:] != b.depth.shape[1:]:
        raise ValueError("Incompatible depth grids")
    for name in names:
        i, j = a.names.index(name), b.names.index(name)
        eligible = np.flatnonzero(a.valid[i] & b.valid[j])
        indices = rng.choice(eligible, min(len(eligible), per_image), replace=False)
        support.append(dict(name=name, eligible=len(eligible), sampled=len(indices)))
        xyz, z = _points(a, i, indices)
        pa.append(xyz)
        depths.append(z)
        pb.append(_points(b, j, indices)[0])
    return np.vstack(pa), np.vstack(pb), np.concatenate(depths), support


def _fit(src, dst):
    for cloud in (src, dst):
        values = np.linalg.svd(cloud - cloud.mean(0), compute_uv=False)
        if len(values) < 2 or values[1] <= 1e-7 * values[0]:
            raise ValueError("Collinear overlap points")
    model = Sim3(*similarity(src, dst))
    if model.s <= 0 or not np.isfinite(model.s):
        raise ValueError("Degenerate similarity")
    return model


def _ransac(src, dst, threshold, rng, minimum):
    best, score = None, (0, -np.inf)
    if len(src) < minimum:
        raise ValueError("Insufficient valid common depth samples")
    for _ in range(256):
        idx = rng.choice(len(src), 3, replace=False)
        try:
            hypothesis = _fit(src[idx], dst[idx])
        except ValueError:
            continue
        error = np.linalg.norm(hypothesis(src) - dst, axis=1)
        keep = error <= threshold
        key = int(keep.sum()), -float(np.sum(error[keep] ** 2))
        if key > score:
            best, score = keep, key
            if key[0] == len(src):
                break
    required = max(minimum, int(np.ceil(0.3 * len(src))))
    if best is None or score[0] < required:
        raise ValueError(f"Insufficient RANSAC support ({score[0]} < {required})")
    for _ in range(5):
        model = _fit(src[best], dst[best])
        keep = np.linalg.norm(model(src) - dst, axis=1) <= threshold
        if keep.sum() < required:
            raise ValueError("Unstable window overlap")
        if np.array_equal(best, keep):
            break
        best = keep
    return _fit(src[best], dst[best]), best


@dataclass
class Edge:
    i: int
    j: int
    measurement: Sim3
    depth: float
    fraction: float
    moment: np.ndarray

    def rms(self, model):
        # Sufficient statistics give exact point-set RMS without retaining
        # clouds or revisiting the compressed prediction files after fitting.
        M = np.column_stack((np.eye(3), -model.s * model.Q, -model.t))
        return float(np.sqrt(max(0.0, np.trace(M @ self.moment @ M.T))))


def _initial(count, edges):
    """Propagate on a maximum support tree with deterministic direction."""
    poses = [None] * count
    poses[0] = Sim3(1.0, np.eye(3), np.zeros(3))
    candidates = sorted(edges, key=lambda e: -e.fraction)
    for _ in range(count - 1):
        for edge in candidates:
            i, j = edge.i, edge.j
            if (poses[i] is None) != (poses[j] is None):
                if poses[i] is None:
                    poses[i] = poses[j].compose(edge.measurement.inverse())
                else:
                    poses[j] = poses[i].compose(edge.measurement)
                break
        else:
            missing = [i for i, p in enumerate(poses) if p is None]
            raise ValueError(f"Disconnected window graph, unsupported windows {missing}")
    return poses


def _joint(count, edges, sigma):
    initial = _initial(count, edges)
    # Parameterize a correction around the initial rotation of each free
    # window. Native translations, rotation vectors, log scales.
    x0 = np.array([np.r_[p.t, np.zeros(3), np.log(p.s)] for p in initial[1:]])

    def decode(x):
        params = x.reshape(-1, 7)
        rot = Rotation.from_rotvec(params[:, 3:6]).as_matrix()
        return [initial[0]] + [
            Sim3(np.exp(v[6]), r @ p.Q, v[:3]) for p, r, v in zip(initial[1:], rot, params)
        ]

    def residual(x):
        poses = decode(x)
        blocks = []
        for e in edges:
            model = poses[e.i].inverse().compose(poses[e.j])
            target = e.measurement
            omega = Rotation.from_matrix(target.Q.T @ model.Q).as_rotvec()
            r = np.r_[(model.t - target.t) / e.depth, omega, np.log(model.s / target.s)]
            # One Cauchy kernel per seven-dimensional relative transform.
            ratio = float(r @ r) / sigma**2
            robust = np.log1p(ratio) / ratio if ratio > 0.0 else 1.0
            blocks.append(np.sqrt(e.fraction * robust) * r)
        return np.concatenate(blocks)

    ij = np.asarray([(e.i, e.j) for e in edges])
    graph = sparse.csr_matrix(
        (np.ones(ij.size), (np.repeat(np.arange(len(edges)), 2), ij.ravel())), shape=(len(edges), count)
    )
    pattern = sparse.kron(graph[:, 1:], np.ones((7, 7)), format="csr")
    start = residual(x0.ravel())
    result = least_squares(
        residual,
        x0.ravel(),
        jac_sparsity=pattern,
        x_scale="jac",
        tr_solver="lsmr",
        max_nfev=100,
        gtol=1e-10,
        ftol=1e-9,
        xtol=1e-10,
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Window optimization failed: {result.message}")
    report = dict(
        backend="scipy.optimize.least_squares / sparse LSMR",
        scipy_version=scipy.__version__,
        nfev=int(result.nfev),
        initial_cost=float(start @ start / 2),
        final_cost=float(result.cost),
        termination=str(result.message),
        fixed_window=0,
    )
    return decode(result.x), report


def _links(count, path):
    pairs = {(i, i + 1): ("adjacent", None) for i in range(count - 1)}
    if path is not None:
        records = json.loads(Path(path).read_text())
        if not isinstance(records, list):
            raise ValueError("links must be a list")
        seen = set()
        for row in records:
            i, j = sorted((row["i"], row["j"]))
            kind = row["kind"]
            if (
                not (
                    isinstance(i, int)
                    and isinstance(j, int)
                    and 0 <= i < j < count
                    and kind in ("adjacent", "overlap", "loop")
                )
                or (i, j) in seen
            ):
                raise ValueError(f"Invalid or duplicate window link {row}")
            seen.add((i, j))
            names = row.get("images")
            if names is not None and (
                not isinstance(names, list) or not names or len(set(names)) != len(names)
            ):
                raise ValueError("Invalid shared image list")
            pairs[i, j] = (kind, names)
    return pairs


def _write(paths, transforms, ordered_names, shape, has_conf, min_conf, out):
    n = len(ordered_names)
    # Keep the depth volume on disk while emitting a single archive.
    arrays = dict(
        image_names=np.asarray(ordered_names),
        intrinsics=np.empty((1, n, 3, 3)),
        extrinsics=np.empty((1, n, 3, 4)),
    )
    owner = []
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        dims = {"depth": (1, n, *shape, 1)}
        if has_conf:
            dims["depth_conf"] = (1, n, *shape)
        for key, size in dims.items():
            arrays[key] = np.lib.format.open_memmap(
                Path(scratch) / (key + ".npy"), mode="w+", dtype=np.float32, shape=size
            )
        seen = set()
        for idx, (path, model) in enumerate(zip(paths, transforms)):
            window = _load(path, min_conf)
            if window.depth.shape[1:] != shape or (window.confidence is not None) != has_conf:
                raise ValueError("Windows must share depth resolution and confidence format")
            for i, name in enumerate(window.names):
                if name in seen:
                    continue
                row = len(seen)
                seen.add(name)
                owner.append(idx)
                R = window.R[i] @ model.Q.T
                C = model(window.C[i])
                arrays["extrinsics"][0, row] = np.column_stack((R, -R @ C))
                arrays["intrinsics"][0, row] = window.K[i]
                valid = window.valid[i]
                depth = np.where(valid, model.s * window.depth[i].astype(float), 0.0).astype(np.float32)
                if not np.isfinite(depth).all():
                    raise ValueError("Invalid depth after window transformation")
                arrays["depth"][0, row, ..., 0] = depth
                if has_conf:
                    arrays["depth_conf"][0, row] = np.where(valid, window.confidence[i], 0.0)
            del window
        if not np.isfinite(arrays["extrinsics"]).all():
            raise ValueError("Invalid output extrinsics")
        np.savez_compressed(out / "predictions.npz", **arrays)
    with zipfile.ZipFile(out / "predictions.npz") as archive:
        if archive.testzip() is not None:
            raise ValueError("Could not verify stitched prediction archive")
    return owner


def stitch(
    windows,
    output,
    *,
    links=None,
    samples=256,
    min_inliers=12,
    threshold=0.02,
    min_conf=None,
    seed=42,
    memory_mb=4096,
):
    """Estimate and jointly adjust adjacent and optional loop Sim(3) edges."""
    started = perf_counter()
    paths = list(map(Path, windows))
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Stitch output must be new: {output}")
    if len(paths) < 2 or len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("At least two distinct window files are required")
    if (
        min(samples, min_inliers) < 3
        or threshold <= 0
        or memory_mb <= 0
        or not np.isfinite([threshold, memory_mb]).all()
        or min_conf is not None
        and not np.isfinite(min_conf)
    ):
        raise ValueError("Invalid window estimation parameters")
    requested = _links(len(paths), links)
    sizes = []
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            sizes.append(sum(item.file_size for item in archive.infolist()))
    # Two uncompressed windows, masks, temporary pixel arrays and graph storage.
    base = 8 * max(sizes) + 65536 * len(requested) + (32 << 20)
    if base > memory_mb * 2**20:
        raise MemoryError("Window loading and graph exceed --memory_mb")
    with np.load(paths[0], allow_pickle=False) as first:
        shape = first["depth"].shape[2:4]
        has_conf = "depth_conf" in first
    names = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            names.update(dict.fromkeys(map(str, data["image_names"])))
    rng = np.random.default_rng(seed)
    measurements, entries = [], {}
    estimate = base
    for (i, j), (kind, selected) in sorted(requested.items()):
        a, b = _load(paths[i], min_conf), _load(paths[j], min_conf)
        common = sorted(set(a.names) & set(b.names))
        if selected is not None:
            if not set(selected) <= set(common):
                raise ValueError(f"Link {(i, j)} specifies images absent from an endpoint")
            common = selected
        entry = entries[i, j] = dict(i=i, j=j, kind=kind, shared_images=len(common))
        estimate = max(estimate, base + 512 * samples * len(common))
        if estimate > memory_mb * 2**20:
            raise MemoryError("Window sample buffers exceed --memory_mb")
        if not common:
            entry["rejected"] = "no shared images"
            del a, b
            continue
        dst, src, z, support = _sample(a, b, common, rng, samples)
        del a, b
        distance = float(np.median(z)) if len(z) else 0.0
        entry.update(samples=len(src), support=support, threshold=threshold * distance)
        try:
            fit, keep = _ransac(src, dst, threshold * distance, rng, min_inliers)
        except ValueError as exc:
            entry["rejected"] = str(exc)
            continue
        W = np.column_stack((dst[keep], src[keep], np.ones(keep.sum())))
        e = Edge(i, j, fit, distance, float(keep.mean()), W.T @ W / len(W))
        measurements.append(e)
        entry.update(inliers=int(keep.sum()), fitted_rms=e.rms(fit), measured_j_to_i=fit.as_dict())
    transforms, solver = _joint(len(paths), measurements, threshold)
    for edge in measurements:
        i, j = edge.i, edge.j
        relative = transforms[i].inverse().compose(transforms[j])
        entries[i, j]["joint_rms"] = edge.rms(relative)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        work = Path(scratch) / "out"
        work.mkdir()
        owners = _write(paths, transforms, list(names), shape, has_conf, min_conf, work)
        report = dict(
            windows=[
                dict(file=p.name, sha256=sha(p), **model.as_dict())
                for p, model in zip(paths, transforms)
            ],
            edges=list(entries.values()),
            solver=solver,
            owner_by_name=dict(zip(names, owners)),
            seed=seed,
            samples_per_image=samples,
            min_inliers=min_inliers,
            relative_threshold=threshold,
            min_confidence=min_conf,
            estimated_working_bytes=estimate,
            seconds=perf_counter() - started,
            links_sha256=sha(links) if links is not None else None,
            predictions_sha256=sha(work / "predictions.npz"),
        )
        (work / "stitch.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        if output.exists():
            raise FileExistsError(output)
        work.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", nargs="+", required=True, help="Ordered prediction archives")
    parser.add_argument("--links", help="JSON overlap and loop list, zero-based window indices")
    parser.add_argument(
        "--output", required=True, help="New directory for predictions.npz and stitch.json"
    )
    parser.add_argument("--samples", type=int, default=256, help="Common samples per shared image")
    parser.add_argument("--threshold", type=float, default=0.02, help="Fraction of median target Z")
    parser.add_argument("--min_inliers", type=int, default=12)
    parser.add_argument("--min_conf", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory_mb", type=int, default=4096)
    report = stitch(**vars(parser.parse_args(argv)))
    print(json.dumps(report["solver"]))


if __name__ == "__main__":
    main()

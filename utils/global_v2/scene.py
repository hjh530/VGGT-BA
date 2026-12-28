"""Calibrated input. Arrays use contiguous indices internally, stable IDs on disk."""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from utils import colmap
from utils.feature_images import feature_size


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rows(a, x):
    return np.einsum("...ij,...j->...i", a, x)


def check_rotation(r):
    if (
        not np.isfinite(r).all()
        or not np.allclose(np.linalg.det(r), 1, atol=1e-3)
        or not np.allclose(r @ r.swapaxes(-1, -2), np.eye(3), atol=1e-3)
    ):
        raise ValueError("Expected finite SO(3) rotations")
    return Rotation.from_matrix(r).as_matrix()


def calibration(c):
    p = np.asarray(c.params, float)
    if c.model == "PINHOLE" and len(p) == 4:
        fx, fy, cx, cy = p
        k = 0.0
    elif (c.model, len(p)) in (("SIMPLE_PINHOLE", 3), ("SIMPLE_RADIAL", 4)):
        fx, cx, cy = p[:3]
        fy, k = fx, (p[3] if len(p) == 4 else 0.0)
    else:
        raise ValueError(f"Unsupported calibration {c.model} / {len(p)} parameters")
    if min(fx, fy, c.width, c.height) <= 0 or not np.isfinite(p).all():
        raise ValueError("Invalid calibration")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), k


def undistort(K, k, uv):
    a = (np.asarray(uv, float) - K[:2, 2]) / K[[0, 1], [0, 1]]
    u = a
    if k:
        # Invert the monotonic branch of r_d = r + k r^3.
        rd = np.linalg.norm(a, axis=-1, keepdims=True)
        r = rd.copy()
        for _ in range(12):
            der = 1 + 3 * k * r * r
            if np.any(der <= 0):
                raise ValueError("Ambiguous radial distortion")
            r -= (r * (1 + k * r * r) - rd) / der
        if not np.allclose(r * (1 + k * r * r), rd, atol=1e-9):
            raise ValueError("Radial inversion did not converge")
        u = a / (1 + k * r * r)
    d = np.concatenate([u, np.ones_like(u[..., :1])], axis=-1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def project(K, k, xyz):
    xy = xyz[..., :2] / xyz[..., 2:3]
    if k:
        xy = xy * (1 + k * (xy**2).sum(-1, keepdims=True))
    return xy * K[[0, 1], [0, 1]] + K[:2, 2]


def camera_metadata(root):
    root = Path(root)
    cams = colmap.read_cameras_binary(root / "cameras.bin")
    images = colmap.read_images_binary(root / "images.bin")
    by_name = {v.name: v for v in images.values()}
    if len(by_name) != len(images):
        raise ValueError("Duplicate model filenames")
    return cams, by_name


def affine(A):
    a = np.asarray(A, float)
    if (
        a.shape != (3, 3)
        or not np.isfinite(a).all()
        or min(a[0, 0], a[1, 1]) <= 0
        or not np.allclose(a[2], [0, 0, 1])
        or a[0, 1]
        or a[1, 0]
    ):
        raise ValueError("Only axis-aligned scaling, crop and pad are supported")
    return a


def transform(A, uv):
    return np.asarray(uv) * A[[0, 1], [0, 1]] + A[:2, 2]


def _mono_confidence(conf, mode, scale, source):
    """Resolve the encoding once for the entire sequence, before sampling."""
    if mode not in ("auto", "omega", "score", "probability", "none"):
        raise ValueError("Unknown confidence mode. Use omega, probability, score, none or auto")
    if conf is None and mode not in ("auto", "none"):
        raise ValueError("Missing depth_conf")
    if mode == "none" or conf is None:
        return (
            None,
            "none",
            dict(source="missing depth_conf" if conf is None else source, formula="p=1"),
        )
    # Non-finite scores must stay invalid even under reciprocal mapping.
    for frame in conf:
        frame[~np.isfinite(frame)] = np.nan
    lo = np.fmin.reduce(conf, axis=None)
    hi = np.fmax.reduce(conf, axis=None)
    if not np.isfinite(lo):
        raise ValueError("No finite depth_conf samples")
    probability = 0 <= lo and hi <= 1
    if mode == "auto":
        mode = "probability" if probability else ("omega" if lo >= 1 else "score")
        source = "auto range"
    elif mode == "omega" and probability:
        # Some Omega exporters already save probabilities. Never remap them.
        mode = "probability"
        source += " (already probability)"
    if mode == "probability":
        if not probability:
            raise ValueError("Probability confidence must be in [0,1]")
        formula = "p=depth_conf"
    elif mode == "omega":
        formula = "p=1-1/max(depth_conf,1)"
        np.maximum(conf, 1, out=conf)
        np.reciprocal(conf, out=conf)
        np.subtract(1, conf, out=conf)
    else:
        formula = "p=max(depth_conf,0)/(max(depth_conf,0)+scale)"
        for frame in conf:
            np.maximum(frame, 0, out=frame)
            frame /= frame + scale
    return conf, mode, dict(source=source, formula=formula)


class Scene:
    def __init__(self, args):
        root = Path(args.scene)
        self.root = root
        self.profile = getattr(args, "profile", None)
        mono = self.profile == "mono_raco"
        native_raco = mono and args.features == "raco-dedode-loma-r"
        self.pred = root / "predictions.npz"
        self.limit = args.memory_mb * (1 << 20)
        with zipfile.ZipFile(self.pred) as z:
            self.base = sum(entry.file_size for entry in z.infolist())
        self.budget(2 * self.base, "prediction load")
        with np.load(self.pred, allow_pickle=False) as data:
            names = data["image_names"]
            if names.ndim != 1 or names.dtype.kind not in "SU":
                raise ValueError("Image names must be a flat string array")
            self.names = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
            n = len(self.names)
            depth = data["depth"]
            if depth.ndim != 5 or depth.shape[0] != 1 or depth.shape[-1] != 1:
                raise ValueError("depth must be 1,N,H,W,1")
            self.depth = depth[0, ..., 0].astype(np.float32, copy=False)
            self.conf = (
                data["depth_conf"][0].astype(np.float32, copy=False)
                if "depth_conf" in data
                else None
            )
            encoding = "auto"
            if mono and args.confidence == "auto" and "confidence_mode" in data:
                encoding = data["confidence_mode"].item()
                if isinstance(encoding, bytes):
                    encoding = encoding.decode()
            if mono and self.conf is not None and self.conf.shape == self.depth.shape + (1,):
                self.conf = self.conf[..., 0]
            ext, K = data["extrinsics"][0].astype(float), data["intrinsics"][0].astype(float)
        if (
            n < 2
            or n != len(set(self.names))
            or len(self.depth) != n
            or ext.shape != (n, 3, 4)
            or not np.isfinite(ext).all()
            or K.shape != (n, 3, 3)
            or self.conf is not None
            and self.conf.shape != self.depth.shape
        ):
            raise ValueError(
                "Need unique names and one depth, K, pose and optional confidence per image"
            )
        meta = json.loads(Path(args.manifest).read_text()) if args.manifest else {}
        if mono and ("rig" in meta or meta.get("relocation")):
            raise ValueError("mono_raco requires independent frame poses without rig or relocation")
        records = meta.get("views", [{"name": name} for name in self.names])
        by_name = {r["name"]: r for r in records}
        if set(by_name) != set(self.names) or len(records) != n:
            raise ValueError("Manifest names must match predictions exactly once")
        self.views = [by_name[name] for name in self.names]
        self.metric = meta.get("units", "model") == "m"
        if meta.get("units", "model") not in ("model", "m") or meta.get("depth_type", "z") != "z":
            raise ValueError("Expected camera-Z depth and centers in the same units")
        self.paths = []
        self.feature_masks, self.feature_mask_sha256 = [], []
        sizes, keys = [], []
        for name, v in zip(self.names, self.views):
            if not name or Path(name).is_absolute() or ".." in Path(name).parts or "\x00" in name:
                raise ValueError("Unsafe image name")
            path = root / "images" / name
            with Image.open(path) as im:
                exif = im.getexif()
                if exif.get(274, 1) != 1:
                    raise ValueError(f"Unsupported EXIF orientation for {name}")
                sizes.append(im.size)
                keys.append((exif.get(271), exif.get(272), im.size))
            self.paths.append(path)
            mask = digest = None
            if mono and v.get("mask") is not None:
                rel = Path(v["mask"])
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError("mask must be a path relative to the scene")
                path = root / rel
                with Image.open(path) as image:
                    if image.size != sizes[-1] or len(image.getbands()) != 1:
                        raise ValueError(f"Expected native-size single-channel mask for {name}")
                    self.budget(self.base + 8 * image.width * image.height, "feature mask")
                    mask = np.asarray(image) > 0
                mask.flags.writeable = False
                self.base += mask.nbytes
                digest = sha(path)
            self.feature_masks.append(mask)
            self.feature_mask_sha256.append(digest)
            if "timestamp" in v and not np.isfinite(float(v["timestamp"])):
                raise ValueError("Invalid timestamp")
        self.sizes = np.array(sizes)
        self.features = (
            self.sizes.copy()
            if native_raco
            else np.array([feature_size(s, args.sp_res) for s in sizes])
        )
        self.Af = np.array([np.diag([*(f / s), 1.0]) for f, s in zip(self.features, self.sizes)])
        h, w = self.depth.shape[1:]
        self.Ad = []
        for v, (iw, ih) in zip(self.views, sizes):
            if any(k in v for k in ("A_feature", "orientation", "distortion")):
                raise ValueError(
                    "Use measured feature scale, native EXIF and a supported COLMAP calibration"
                )
            if "A_depth" not in v and (abs(w * ih / iw - h) > 16.01 or max(iw / ih, ih / iw) > 2):
                raise ValueError("Ambiguous crop/padding. Supply A_depth in manifest")
            self.Ad.append(affine(v.get("A_depth", np.diag([w / iw, h / ih, 1.0]))))
        self.Ad = np.array(self.Ad)
        for i, a in enumerate(self.Ad):
            lo = np.ceil(a[:2, 2] - 0.5).astype(int)
            hi = np.ceil(transform(a, self.sizes[i]) - 0.5).astype(int)
            x0, y0 = np.maximum(lo, 0)
            x1, y1 = np.minimum(hi, [w, h])
            if x0 >= x1 or y0 >= y1:
                raise ValueError("Depth grid does not intersect native image")
            # Padded prediction pixels contain no evidence for covisibility.
            self.depth[i, :y0] = self.depth[i, y1:] = 0
            self.depth[i, :, :x0] = self.depth[i, :, x1:] = 0
        self.Ad_inv = np.linalg.inv(self.Ad)
        self.conf_mode = args.confidence
        self.conf_scale = args.score_scale
        if self.conf_scale <= 0 or not np.isfinite(self.conf_scale):
            raise ValueError("score_scale must be positive")
        self.conf_stats = None
        if self.conf is not None:
            sample = self.conf.ravel()[:: max(1, self.conf.size // 100000)]
            sample = sample[np.isfinite(sample)]
            if len(sample):
                self.conf_stats = np.percentile(sample, [0, 10, 50, 90, 100]).tolist()
        self.conf_mapping = None
        self.probability_map = mono or args.confidence == "omega"
        if self.probability_map:
            source = "--confidence"
            if self.conf_mode == "auto":
                self.conf_mode = meta.get("confidence", encoding)
                source = (
                    "manifest.confidence" if "confidence" in meta else "predictions.confidence_mode"
                )
            self.conf, self.conf_mode, self.conf_mapping = _mono_confidence(
                self.conf, self.conf_mode, self.conf_scale, source
            )
        else:
            if args.confidence == "auto":
                self.conf_mode = "none" if self.conf is None or np.all(self.conf == 1) else "score"
            if self.conf_mode != "none" and self.conf is None:
                raise ValueError("Missing depth_conf")
            if self.conf_mode == "probability" and (
                np.nanmin(self.conf) < 0 or np.nanmax(self.conf) > 1
            ):
                raise ValueError("Probability confidence must be in [0,1]")
        self.calibration_stats = {}
        self.cameras = {}
        self.explicit = bool(args.intrinsics_model)
        if self.explicit:
            cams, mapping = camera_metadata(args.intrinsics_model)
            images = [mapping[name] for name in self.names]
            self.cam_ids = [im.camera_id for im in images]
            self.cameras = {i: cams[i] for i in self.cam_ids}
        else:
            k_native = self.Ad_inv @ K
            if not np.allclose(k_native[:, 2], [0, 0, 1]) or np.any(k_native[:, [0, 1], [1, 0]]):
                raise ValueError("Unsupported prediction intrinsics")
            groups = {}
            self.cam_ids = [
                int(v["camera_id"]) if "camera_id" in v else groups.setdefault(key, len(groups) + 1)
                for v, key in zip(self.views, keys)
            ]
            if any("camera_id" in v for v in self.views) and not all(
                "camera_id" in v for v in self.views
            ):
                raise ValueError("Specify every intrinsic group or none")
            for gid in sorted(set(self.cam_ids)):
                idx = np.flatnonzero(np.array(self.cam_ids) == gid)
                raw = k_native[idx][:, [0, 1, 0, 1], [0, 1, 2, 2]]
                self.calibration_stats[str(gid)] = dict(std=raw.std(0).tolist(), count=len(idx))
                self.cameras[gid] = colmap.Camera(gid, "PINHOLE", *sizes[idx[0]], np.median(raw, 0))
        self.ids = np.array(
            [
                int(v.get("view_id", images[i].id if self.explicit else i + 1))
                for i, v in enumerate(self.views)
            ]
        )
        if (
            len(set(self.ids)) != n
            or self.ids.min() < 1
            or self.ids.max() >= 2147483647
            or min(self.cam_ids) < 1
            or max(self.cam_ids) >= 2147483647
        ):
            raise ValueError("Invalid or duplicate COLMAP IDs")
        for i, g in enumerate(self.cam_ids):
            c = self.cameras[g]
            if sizes[i] != (c.width, c.height) or int(self.views[i].get("camera_id", g)) != g:
                raise ValueError("Camera ID or image size mismatch")
        self.K, self.radial = map(
            np.asarray, zip(*(calibration(self.cameras[g]) for g in self.cam_ids))
        )
        self.Kd, self.Kf = self.Ad @ self.K, self.Af @ self.K
        if mono:
            for array in (self.K, self.Kd, self.Kf, self.radial):
                array.flags.writeable = False
        self._bodies(meta, check_rotation(ext[:, :, :3]), ext[:, :, 3])
        self.kp = []
        self.budget(self.base + n * n * 160, "candidate graph")

    def _bodies(self, meta, R, t):
        self.relocation = meta.get("relocation", {})
        self.rig = "rig" in meta
        n = len(R)
        self.Rcb = np.tile(np.eye(3), (n, 1, 1))
        self.tcb = np.zeros((n, 3))
        self.body = np.arange(n)
        if self.rig:
            if (
                not self.explicit
                or "units" not in meta
                or meta["rig"].get("units") != meta.get("units")
            ):
                raise ValueError("Fixed rig requires calibration and matching explicit units")
            groups, seen, times = {}, set(), {}
            for i, v in enumerate(self.views):
                sensor = str(v["sensor_id"])
                key = str(v["device_id"]), str(v["body_id"])
                if (key, sensor) in seen or times.setdefault(key, v["timestamp"]) != v["timestamp"]:
                    raise ValueError("Ambiguous rig synchronization")
                seen.add((key, sensor))
                self.body[i] = groups.setdefault(key, len(groups))
                T = np.asarray(meta["rig"]["T_CB"][sensor], float)
                if (
                    T.shape != (4, 4)
                    or not np.allclose(T[3], [0, 0, 0, 1])
                    or not np.isfinite(T).all()
                ):
                    raise ValueError("Invalid T_CB")
                self.Rcb[i], self.tcb[i] = check_rotation(T[:3, :3]), T[:3, 3]
        rb = self.Rcb.transpose(0, 2, 1) @ R
        tb = rows(self.Rcb.transpose(0, 2, 1), t - self.tcb)
        cb = -rows(rb.transpose(0, 2, 1), tb)
        self.R = np.array(
            [
                Rotation.from_matrix(rb[self.body == i]).mean().as_matrix()
                for i in range(self.body.max() + 1)
            ]
        )
        self.C = np.array([cb[self.body == i].mean(0) for i in range(len(self.R))])
        self.R.flags.writeable = self.C.flags.writeable = False

    def budget(self, size, label):
        if size > self.limit:
            raise MemoryError(
                f"{label} estimate {size / 2**20:.1f} MiB exceeds {self.limit / 2**20:g} MiB"
            )

    def camera_poses(self, R, C):
        r = self.Rcb @ R[self.body]
        return r, C[self.body] - rows(r.transpose(0, 2, 1), self.tcb)

    def rays(self, i, uv):
        return undistort(self.K[i], self.radial[i], uv)

    def project(self, i, xyz_camera):
        return project(self.K[i], self.radial[i], xyz_camera)

    def depth_samples(self, i, uv):
        xy = transform(self.Ad[i], uv)
        h, w = self.depth.shape[1:]
        good = np.all((xy >= 0) & (xy < [w, h]), axis=-1)
        x, y = np.floor(np.where(good[..., None], xy, 0)).astype(int).T
        z = self.depth[i, y, x].astype(float)
        prob = np.ones_like(z)
        if self.conf_mode != "none":
            p = self.conf[i, y, x].astype(float)
            if self.probability_map:
                prob = p  # depth_weights applies the 0.05 floor only when weighting.
            else:
                if self.conf_mode == "score":
                    p = np.maximum(p, 0)
                    p = p / (p + self.conf_scale)
                prob = np.clip(p, 0.05, 1.0)
        return np.where(good & (z > 0) & np.isfinite(z + prob), z, np.nan), prob

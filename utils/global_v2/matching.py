"""Image proposals and immutable raw match cache. All pairs are in ascending index order."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from utils.feature_images import load_feature_images
from utils.pairs import generate_pairs
from .scene import sha, transform
from .raco_frontend import LOMA_WEIGHT_HASHES, frontend_config, native_features, valid_native

ROOT = Path(__file__).resolve().parents[2]


def prior_pairs(s, limit):
    if s.metric:
        limit = 10.0
    if limit is None or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Set --prior_distance in model units")
    r, c = s.camera_poses(s.R, s.C)

    def order(i):
        v = s.views[i]
        return (
            str(v.get("sensor_id", "")),
            str(v.get("group", "")),
            float(v.get("timestamp", 0)),
            int(s.ids[i]),
        )

    indices = sorted(range(len(c)), key=order)
    out = set()
    for pos, i in enumerate(indices):
        later = np.array(indices[pos + 1 :], int)
        distance = np.linalg.norm(c[later] - c[i], axis=1)
        ok = (distance <= limit) & ((r[later, 2] @ r[i, 2]) > 0.5 + 1e-12)
        nearest = later[ok][np.argsort(distance[ok], kind="stable")[:39]]
        out.update(tuple(sorted((i, int(j)))) for j in nearest if s.body[i] != s.body[j])
    return out


def read_list(path, names, cap=False):
    ids = {name: i for i, name in enumerate(names)}
    pairs = set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        a, b = line.split()
        if a not in ids or b not in ids or a == b:
            raise ValueError(f"Invalid pair {line}")
        pair = tuple(sorted((ids[a], ids[b])))
        if cap and pair in pairs:
            raise ValueError(f"Duplicate pair {line}")
        pairs.add(pair)
    if cap and pairs and np.bincount(np.asarray(list(pairs)).ravel()).max() > 39:
        raise ValueError("Candidate degree exceeds 39")
    return pairs


def pair_config(args):
    """Parameters used to build the geometry graph, before any matching."""
    if getattr(args, "pairs_file", None):
        return dict(source="fixed", max_pairs_per_image=39 if args.pair_mode == "geometry" else None)
    if args.pair_mode == "prior":
        return dict(source="prior", distance=args.prior_distance)
    return dict(source=args.pair_mode, grid_size=16, visibility_threshold=0.10, min_visible_points=8,
                min_parallax_deg=1.5, min_baseline_ratio=0.02, max_pairs_per_image=39,
                ensure_nonisolated=True, air_ground_adaptive=True)


def proposals(s, args):
    sources = {}

    def add(pairs, source):
        for p in pairs:
            sources.setdefault(p, []).append(source)

    if args.pairs_file:
        add(read_list(args.pairs_file, s.names, args.pair_mode == "geometry"), "fixed")
    else:
        if args.pair_mode in ("geometry", "union"):
            r, c = s.camera_poses(s.R, s.C)
            ext = np.concatenate([r, -r @ c[..., None]], axis=2)
            # The existing sampler uses integer array indices as centers.
            k = s.Kd.copy()
            k[:, :2, 2] -= 0.5
            batch = min(16, max(1, (s.limit - s.base) // (len(r) * 256 * 512)))
            s.budget(s.base + len(r) * 256 * batch * 512 + len(r) ** 2 * 160, "pair sampling")
            geometry = pair_config(args)
            geometry.pop("source")
            add(
                generate_pairs(
                    s.names,
                    ext,
                    intrinsics=k,
                    depth=s.depth,
                    depth_conf=s.conf,
                    radial=s.radial,
                    source_batch_size=batch,
                    **geometry,
                ),
                "geometry",
            )
        if args.pair_mode in ("prior", "union"):
            add(prior_pairs(s, args.prior_distance), "prior")
    if args.loops:
        add(read_list(args.loops, s.names), "external_loop")
    if not sources:
        raise ValueError("No matching candidates")
    if getattr(args, "profile", None) == "mono_raco":
        degree = np.bincount(np.asarray(list(sources)).ravel())
        if degree.max() > 39:
            raise ValueError("mono_raco candidate degree exceeds 39 including external loops")
    return dict(sorted(sources.items()))


def _masks(s):
    return getattr(s, "feature_masks", [None] * len(s.names))


def identity(s, args, sources):
    config = frontend_config(getattr(s, "profile", None), args.features)
    mask_hashes = getattr(s, "feature_mask_sha256", None)
    if mask_hashes is None:
        mask_hashes = [
            hashlib.sha256(np.ascontiguousarray(m)).hexdigest() if m is not None else None
            for m in _masks(s)
        ]
    return dict(
        version=5,
        feature_mask_sha256=mask_hashes,
        frontend_config=config,
        images=[(name, sha(path)) for name, path in zip(s.names, s.paths)],
        predictions=sha(s.pred),
        manifest=sha(args.manifest) if args.manifest else None,
        view_ids=s.ids.tolist(),
        native_wh=s.sizes.tolist(),
        cameras=s.cam_ids,
        K=s.K.tolist(),
        radial=s.radial.tolist(),
        A_feature=s.Af.tolist(),
        A_depth=s.Ad.tolist(),
        pairs=[[i, j, v] for (i, j), v in sources.items()],
        mode=args.pair_mode,
        pairing=pair_config(args),
        confidence=getattr(s, "conf_mode", None),
        score_scale=getattr(s, "conf_scale", None),
        distance=args.prior_distance,
        frontend=args.features,
        cap=None if config.get("native_resolution") else args.sp_res,
        weights=(
            dict(LOMA_WEIGHT_HASHES)
            if args.features != "superpoint"
            else sha(ROOT / "weights/sp_lg_100h.ckpt")
        ),
        implementation={
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                ROOT / "run_ba.py",
                Path(__file__),
                Path(__file__).with_name("scene.py"),
                Path(__file__).with_name("raco_frontend.py"),
                ROOT / "utils/pairs.py",
                ROOT / "utils/feature_images.py",
                ROOT / "lightglue/models/matchers/lightglue.py",
                ROOT / "lightglue/superpoint.py",
            ]
        },
    )


def _frontend(name, device, *, mono_config=None):
    if name == "raco-dedode-loma-r":
        from run_ba import load_raco_dedode_loma_frontend

        return load_raco_dedode_loma_frontend(device, mono_config=mono_config)
    if name != "superpoint":
        raise ValueError("Unsupported global frontend")
    from lightglue.superpoint import SuperPoint
    from lightglue.models.matchers.lightglue import LightGlue

    sp = SuperPoint(
        dict(
            max_num_keypoints=8192,
            force_num_keypoints=False,
            detection_threshold=0.005,
            nms_radius=3,
            trainable=False,
        )
    )
    lg = LightGlue(dict(filter_threshold=0.1, flash=True, checkpointed=True))
    state = torch.load(ROOT / "weights/sp_lg_100h.ckpt", map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    for net, tag in [(sp, "superpoint."), (lg, "model.")]:
        weights = {k[len(tag) :]: v for k, v in state.items() if k.startswith(tag)}
        incompatible = net.load_state_dict(weights, strict=False)
        if set(incompatible.missing_keys).intersection(dict(net.named_parameters())):
            raise ValueError(f"Incomplete {tag} weights")
    return sp.eval().to(device), None, lg.eval().to(device), None


def _lightglue_resize(wh):
    """The bundled LightGlue.forward expects HW and swaps to XY internally."""
    return np.asarray(wh)[[1, 0]]


@torch.inference_mode()
def extract(s, pairs, name):
    from run_ba import raco_features, loma_match_indices

    config = frontend_config(getattr(s, "profile", None), name)
    native = config.get("native_resolution", False)
    cap = config["max_keypoints"]
    loma = name != "superpoint"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Include the quadratic assignment matrix and its temporary copies.
    nbytes = int(s.features.prod(1).max()) * 280 + (4000 if loma else 350) * (1 << 20) + 4 * cap**2 * 5
    if device == "cuda" and torch.cuda.mem_get_info()[0] < nbytes:
        raise MemoryError(f"Insufficient CUDA memory, estimated {nbytes / 2**20:.0f} MiB")
    estimate = (
        s.base
        + int(s.sizes.prod(1).max()) * 16
        + len(s.names) * cap * 1056
        + len(pairs) * cap * 32
        + nbytes
    )
    s.budget(estimate, "frontend including descriptors and matching scratch")
    detector, descriptor, matcher, filt = (
        _frontend(name, device, mono_config=config) if native else _frontend(name, device)
    )
    desc, xy, masks = [], [], []
    for i, path in enumerate(s.paths):
        image = load_feature_images([str(path)], int(max(s.features[i]))).to(device)
        if native:
            if tuple(image.shape[-2:][::-1]) != tuple(s.sizes[i]):
                raise ValueError("mono_raco requires native-resolution RaCo detection")
            raw = native_features(detector, descriptor, image[0], _masks(s)[i], config)
        elif loma:
            raw = raco_features(detector, descriptor, image[0])
        else:
            raw = detector({"image": image.mean(1, keepdim=True)})
        p = raw["keypoints"][0].cpu().numpy()
        d = raw["descriptors"][0].cpu().numpy()
        valid = ((p >= 0) & (p < s.features[i])).all(1) & np.isfinite(d).all(1)
        if "valid" in raw:
            valid &= raw["valid"][0].cpu().numpy().astype(bool)
        masks.append(valid)
        xy.append(p[valid])
        s.kp.append(transform(np.linalg.inv(s.Af[i]), p))
        desc.append(d[valid])
    ids = [np.flatnonzero(mask) for mask in masks]
    matches = {}
    for idx, (i, j) in enumerate(pairs):
        if not len(ids[i]) or not len(ids[j]):
            matches[i, j] = np.empty((0, 3), np.float32)
            continue
        if loma:
            m, score = loma_match_indices(
                matcher,
                filt,
                xy[i],
                xy[j],
                desc[i],
                desc[j],
                s.features[i],
                s.features[j],
                return_scores=True,
            )
        else:
            batch = {}
            for k, v in enumerate((i, j)):
                for key, data in [
                    ("keypoints", xy[v]),
                    ("descriptors", desc[v]),
                    ("resize", _lightglue_resize(s.features[v])),
                ]:
                    batch[f"{key}{k}"] = torch.as_tensor(data[None], device=device)
            res = matcher(batch)
            m, score = res["matches"][0].cpu().numpy(), res["scores"][0].cpu().numpy()
        matches[i, j] = np.column_stack([ids[i][m[:, 0]], ids[j][m[:, 1]], score]).astype(np.float32)
        if (idx + 1) % 100 == 0:
            print(f"Matched {idx + 1}/{len(pairs)} pairs", flush=True)
    return (
        matches,
        masks,
        dict(
            device=device,
            frontend_config=config,
            estimated_gpu_bytes=nbytes if device == "cuda" else None,
            estimated_total_bytes=estimate,
        ),
    )


def _cache_ends(ends, expected, total):
    if (
        ends.shape != (expected,)
        or ends.dtype.kind not in "iu"
        or not expected
        or ends[0] < 0
        or (ends[1:] < ends[:-1]).any()
        or ends[-1] != total
    ):
        raise ValueError("Invalid match cache offsets or incomplete pair/view coverage")
    return ends[:-1]


def raw_cache(s, args, sources, out):
    key = json.loads(json.dumps(identity(s, args, sources)))
    dest = out / "matches.npz"
    if args.match_cache:
        import shutil

        src = Path(args.match_cache)
        meta = json.loads((src / "matches.json").read_text())
        if meta["identity"] != key or sha(src / "matches.npz") != meta["sha256"]:
            raise ValueError("Match cache identity or checksum mismatch")
        s.budget(s.base + 3 * (src / "matches.npz").stat().st_size, "match cache")
        shutil.copyfile(src / "matches.npz", dest)
        with np.load(dest, allow_pickle=False) as data:
            if not {"xy", "valid", "rows", "kp_end", "match_end"} <= set(data):
                raise ValueError("Incomplete match cache")
            xy, valid, rows = data["xy"], data["valid"], data["rows"]
            if (
                xy.ndim != 2
                or xy.shape[1] != 2
                or valid.shape != (len(xy),)
                or valid.dtype != np.bool_
                or rows.ndim != 2
                or rows.shape[1] != 3
            ):
                raise ValueError("Invalid match cache layout")
            kp_idx = _cache_ends(data["kp_end"], len(s.names), len(xy))
            pair_idx = _cache_ends(data["match_end"], len(sources), len(rows))
            s.kp = np.split(xy, kp_idx)
            masks = np.split(valid, kp_idx)
            matches = dict(zip(sources, np.split(rows, pair_idx)))
        resources = dict(reused=True, frontend_config=key["frontend_config"])
    else:
        matches, masks, resources = extract(s, sources, args.features)
        if set(matches) != set(sources):
            raise ValueError("Incomplete candidate coverage in matching")
        matches = {k: matches[k] for k in sources}
        np.savez(
            dest,
            xy=np.concatenate(s.kp),
            valid=np.concatenate(masks),
            kp_end=np.cumsum(list(map(len, s.kp))),
            rows=np.concatenate(list(matches.values())),
            match_end=np.cumsum(list(map(len, matches.values()))),
        )
    if len(s.kp) != len(s.names) or len(masks) != len(s.names) or len(matches) != len(sources):
        raise ValueError("Incomplete feature cache")
    config = key["frontend_config"]
    native = config.get("native_resolution", False)
    if native:
        for k, mask, wh, region in zip(s.kp, masks, s.sizes, _masks(s)):
            if (
                len(k) > config["max_keypoints"]
                or len(mask) != len(k)
                or not valid_native(k[mask], wh, config["border_px"], region).all()
            ):
                raise ValueError("Invalid mono_raco keypoint budget, mask or border")
    for (i, j), m in matches.items():
        if m.shape[1:] != (3,) or not np.isfinite(m).all():
            raise ValueError("Invalid raw match")
        if native and ((m[:, 2] <= config["filter_threshold"]) | (m[:, 2] > 1)).any():
            raise ValueError("LoMa-R scores violate the configured filter threshold")
        for col, v in enumerate([i, j]):
            f = m[:, col].astype(int)
            if (
                np.any(f != m[:, col])
                or np.any(f < 0)
                or np.any(f >= len(s.kp[v]))
                or not masks[v][f].all()
                or not np.isfinite(s.kp[v][f]).all()
            ):
                raise ValueError("Invalid feature reference")
        m.flags.writeable = False
    (out / "matches.json").write_text(json.dumps(dict(identity=key, sha256=sha(dest)), indent=2))
    return matches, resources

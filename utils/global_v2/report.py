"""Read-only analysis of pose snapshots. Never feeds alignment back to reconstruction."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from utils import colmap
from utils.metrics import angle_deg, similarity, iter_metric_blocks
from .scene import sha


def dump(path, obj):
    def encode(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(str(type(v)))

    with Path(path).open("w") as stream:
        json.dump(obj, stream, default=encode, allow_nan=False, indent=2)


def write_csv(path, items, required):
    fields = dict.fromkeys(required)
    for item in items:
        fields.update(dict.fromkeys(item))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(items)


def references(root):
    if root is None:
        return {}
    imgs = colmap.read_images_binary(Path(root) / "images.bin")
    poses = {im.name: (im.qvec2rotmat(), -im.qvec2rotmat().T @ im.tvec) for im in imgs.values()}
    if len(poses) != len(imgs):
        raise ValueError("Ambiguous GT association")
    return poses


# Per pair includes both relative transforms, gathered poses, indices,
# mask, angular residuals, and transient matrix products used by NumPy.
_PAIR_BYTES = 768
_VIEW_BYTES = 4096  # alignment, per-view details and temporal rows


def _require(required, limit):
    if required > limit:
        raise MemoryError(
            f"Report working set needs at least {required / 2**20:.2f} MiB, "
            f"--memory_mb allows {limit / 2**20:.2f} MiB"
        )


def _blocks(n, limit, resident):
    _require(resident + _PAIR_BYTES, limit)
    capacity = (limit - resident) // _PAIR_BYTES
    source = min(n, 32, max(1, int(np.sqrt(capacity / 16))))
    target = min(n, 1024, capacity // source)
    return source, target


def _all_pairs(R, C, rg, cg, source, target):
    def ext(rot, cen):
        return np.concatenate([rot, -rot @ cen[..., None]], 2)

    rotation = translation = 0.0
    nr = nt = 0
    for _, re, te, valid in iter_metric_blocks(
        ext(R, C), ext(rg, cg), source_block=source, target_block=target
    ):
        nr += re.size
        nt += int(valid.sum())
        rotation += re.sum()
        translation += te[valid].sum()
    return dict(
        rre_deg=rotation / nr,
        rte_deg=translation / nt if nt else None,
        rre_count=nr,
        rte_count=nt,
        zero_baselines=nr - nt,
    )


def _timestamp(v):
    try:
        value = float(v.get("timestamp"))
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _temporal(names, views, R, C, gt, scale):
    """Build adjacency before checking endpoint validity or GT availability."""
    groups = defaultdict(list)
    for i, v in enumerate(views):
        if v.get("sensor_id") is not None:
            groups[str(v.get("device_id", "")), str(v["sensor_id"])].append(i)
    adj = []
    ambiguous = 0
    for (device, sensor), rows in groups.items():
        times = {i: _timestamp(views[i]) for i in rows}
        counts = Counter(times.values())
        # Prediction order can be arbitrary. An explicit physical frame index
        # remains reliable even when a timestamp is missing.
        if all(views[i].get("frame_index") is not None for i in rows):
            frame = {i: views[i]["frame_index"] for i in rows}
            if not all(isinstance(k, int) for k in frame.values()) or len(
                set(frame.values())
            ) != len(rows):
                ambiguous += 1
                continue
            rows.sort(key=frame.get)
        elif None in counts:
            ambiguous += 1
            continue
        else:
            rows.sort(key=times.get)
        for i, j in zip(rows, rows[1:]):
            u, v = times[i], times[j]
            if u is None or v is None or v <= u or counts[u] > 1 or counts[v] > 1:
                continue
            if names[i] not in gt or names[j] not in gt:
                continue
            ri, ci = gt[names[i]]
            rj, cj = gt[names[j]]
            # inv(T_WCi) T_WCj is invariant to a global rigid transform.
            da = (R[i] @ R[j].T) @ (ri @ rj.T).T
            item = dict(
                device=device,
                sensor=sensor,
                first=names[i],
                second=names[j],
                dt=v - u,
                rotation_deg=angle_deg(da),
            )
            if scale is not None:
                dp = scale * (R[i] @ (C[j] - C[i]))
                dg = ri @ (cj - ci)
                item["translation"] = np.linalg.norm(dp - dg)
            adj.append(item)
    return adj, ambiguous


def evaluate(names, views, R, C, gt, *, memory_mb=16384, resident_bytes=0):
    limit = int(memory_mb * 2**20)
    resident = resident_bytes + len(names) * _VIEW_BYTES
    _require(resident, limit)
    valid = np.array([i for i, n in enumerate(names) if n in gt], dtype=int)
    out = dict(common=len(valid))
    errors, adj = {}, []
    if len(valid) < 3:
        out["evaluation"] = "no GT" if not gt else "insufficient common views"
        return out, errors, adj
    source, target = _blocks(len(valid), limit, resident)
    rg, cg = (np.array(a) for a in zip(*(gt[names[i]] for i in valid)))
    rp, cp = R[valid], C[valid]
    if not all(np.isfinite(a).all() for a in (rp, cp, rg, cg)):
        out["evaluation"] = "nonfinite pose"
        return out, errors, adj
    out.update(
        metric_source_block=source,
        metric_target_block=target,
        estimated_peak_bytes=resident + _PAIR_BYTES * source * target,
        **_all_pairs(rp, cp, rg, cg, source, target),
    )
    try:
        scale, q, t, rank = similarity(cp, cg, return_rank=True)
    except (ValueError, np.linalg.LinAlgError) as exc:
        scale = None
        out.update(evaluation="degenerate alignment", alignment_reason=str(exc))
    else:
        # The optimum proper rotation is independent of the positive scale.
        rotated = cp @ q.T
        residual = scale * rotated + t - cg
        se3 = rotated - rotated.mean(0) - (cg - cg.mean(0))
        ate = np.linalg.norm(residual, axis=1)
        out.update(
            evaluation="ok" if rank >= 2 else "global rotation unobservable",
            global_rotation_observable=rank >= 2,
            covariance_rank=rank,
            scale=scale,
            sim3_ate=np.sqrt(np.mean(ate**2)),
            se3_ate=np.sqrt(np.mean(np.sum(se3**2, 1))),
        )
        for i, a in zip(valid, ate):
            errors[i] = dict(center_error=a)
        if rank >= 2:
            ang = angle_deg((rp @ q.T) @ rg.transpose(0, 2, 1))
            out.update(rotation_median_deg=np.median(ang), rotation_p90_deg=np.percentile(ang, 90))
            for i, b in zip(valid, ang):
                errors[i]["rotation_deg"] = b
    adj, ambiguous = _temporal(names, views, R, C, gt, scale)
    out.update(
        temporal_pairs=len(adj),
        temporal_ambiguous_streams=ambiguous,
        temporal_status="evaluated" if adj else "not evaluable",
        translation_rpe_rmse=(
            np.sqrt(np.mean([a["translation"] ** 2 for a in adj]))
            if adj and scale is not None
            else None
        ),
        rotation_rpe_median_deg=np.median([a["rotation_deg"] for a in adj]) if adj else None,
    )
    return out, errors, adj


def report(src, dest, gt_path=None, *, memory_mb=16384):
    src, dest = Path(src), Path(dest)
    limit = int(memory_mb * 2**20)
    # Include checksum buffers, expanded Python JSON and COLMAP records,
    # alignment arrays and retained CSV/JSON output rows. No N² storage.
    manifest = src / "run.json"
    resident = 2 * 2**20 + 12 * manifest.stat().st_size
    if gt_path:
        resident += 24 * (Path(gt_path) / "images.bin").stat().st_size
    _require(resident, limit)
    meta = json.loads(manifest.read_text())
    names = meta["names"]
    resident += 1536 * len(names) * len(meta["stages"])
    _require(resident + _VIEW_BYTES * len(names), limit)
    gt = references(gt_path)
    stages, views, pairs = [], [], []
    previous = None
    for stage in meta["stages"]:
        path = src / stage["file"]
        if path.parent != src or sha(path) != stage["sha256"]:
            raise ValueError("Corrupt pose snapshot")
        source = stage["pose_source"]
        if source != previous or not stages:
            with np.load(path, allow_pickle=False) as data:
                for field in ("Rc.npy", "Cc.npy"):
                    if data.zip.getinfo(field).file_size > 1024 + 72 * len(names):
                        raise ValueError(f"Unexpected pose array size for {field}")
                R, C = data["Rc"], data["Cc"]
            if R.shape != (len(names), 3, 3) or C.shape != (len(names), 3):
                raise ValueError("Unexpected pose array shape")
            score, details, adj = evaluate(
                names, meta["views"], R, C, gt, memory_mb=memory_mb, resident_bytes=resident
            )
            previous = source
        row = {k: v for k, v in stage.items() if not isinstance(v, (list, dict))}
        row.update(score)
        stages.append(row)
        for i, (name, view) in enumerate(zip(names, meta["views"])):
            views.append(
                dict(
                    stage=row["stage"],
                    name=name,
                    view_id=meta["ids"][i],
                    camera_id=meta["camera_ids"][i],
                    sensor_id=view.get("sensor_id"),
                    body_id=view.get("body_id"),
                    timestamp=view.get("timestamp"),
                    status=stage["status_by_view"][i],
                    support=stage["support"][i],
                    **details.get(i, {}),
                )
            )
        pairs.extend(dict(stage=row["stage"], **item) for item in adj)
    write_csv(dest / "stages.csv", stages, ["stage"])
    write_csv(dest / "views.csv", views, ["stage", "name"])
    write_csv(
        dest / "adjacent.csv",
        pairs,
        ["stage", "device", "sensor", "first", "second", "dt", "translation", "rotation_deg"],
    )
    dump(
        dest / "report.json",
        dict(
            run=meta,
            report_memory_mb=memory_mb,
            units="reference units" if gt else meta["units"],
            gt_checksum=sha(Path(gt_path) / "images.bin") if gt else None,
            stages=stages,
            views=views,
            adjacent=pairs,
        ),
    )
    return stages

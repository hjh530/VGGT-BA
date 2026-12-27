"""Read-only analysis of pose snapshots. Never feeds alignment back to reconstruction."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from utils import colmap
from utils.metrics import angle_deg, similarity, compute_metrics
from .scene import sha


def dump(path, obj):
    def encode(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(str(type(v)))

    Path(path).write_text(json.dumps(obj, default=encode, allow_nan=False, indent=2))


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


def evaluate(names, views, R, C, gt):
    valid = np.array([i for i, n in enumerate(names) if n in gt], dtype=int)
    out = dict(common=len(valid))
    errors, adj = {}, []
    if len(valid) < 3:
        out["evaluation"] = "no GT" if not gt else "insufficient common views"
        return out, errors, adj
    rg, cg = (np.array(a) for a in zip(*(gt[names[i]] for i in valid)))
    if np.linalg.norm(np.ptp(cg, axis=0)) < 1e-12 or np.linalg.norm(np.ptp(C[valid], axis=0)) < 1e-12:
        out["evaluation"] = "degenerate baseline"
        return out, errors, adj
    scale, q, t = similarity(C[valid], cg)
    _, q1, t1 = similarity(C[valid], cg, False)
    r = R @ q.T
    c = scale * C @ q.T + t
    ate = np.linalg.norm(c[valid] - cg, axis=1)
    ang = angle_deg(r[valid] @ rg.transpose(0, 2, 1))
    out.update(
        evaluation="ok",
        scale=scale,
        sim3_ate=np.sqrt(np.mean(ate**2)),
        se3_ate=np.sqrt(np.mean(np.sum((C[valid] @ q1.T + t1 - cg) ** 2, 1))),
        rotation_median_deg=np.median(ang),
        rotation_p90_deg=np.percentile(ang, 90),
    )

    def ext(rot, cen):
        return np.concatenate([rot, -rot @ cen[..., None]], 2)

    re, te, mask = compute_metrics(ext(R[valid], C[valid]), ext(rg, cg), return_mask=True)
    out.update(
        rre_deg=re.mean(), rte_deg=te.mean() if te.size else None, zero_baselines=int((~mask).sum())
    )
    for i, a, b in zip(valid, ate, ang):
        errors[i] = dict(center_error=a, rotation_deg=b)
    groups = defaultdict(list)
    for i, v in enumerate(views):
        if "sensor_id" in v and "timestamp" in v:
            groups[(str(v.get("device_id", "")), str(v["sensor_id"]))].append((float(v["timestamp"]), i))
    for (device, sensor), items in groups.items():
        items.sort()
        for (u, i), (v, j) in zip(items, items[1:]):
            if v <= u or i not in errors or j not in errors:
                continue
            ri, ci = gt[names[i]]
            rj, cj = gt[names[j]]
            # inv(T_WCi) T_WCj differs from the all-pairs W2C measurement.
            dp = r[i] @ (c[j] - c[i])
            dg = ri @ (cj - ci)
            da = (r[i] @ r[j].T) @ (ri @ rj.T).T
            adj.append(
                dict(
                    device=device,
                    sensor=sensor,
                    first=names[i],
                    second=names[j],
                    dt=v - u,
                    translation=np.linalg.norm(dp - dg),
                    rotation_deg=angle_deg(da),
                )
            )
    out.update(
        temporal_pairs=len(adj),
        translation_rpe_rmse=(np.sqrt(np.mean([a["translation"] ** 2 for a in adj])) if adj else None),
        rotation_rpe_median_deg=np.median([a["rotation_deg"] for a in adj]) if adj else None,
    )
    return out, errors, adj


def report(src, dest, gt_path=None):
    src, dest = Path(src), Path(dest)
    meta = json.loads((src / "run.json").read_text())
    gt = references(gt_path)
    names = meta["names"]
    stages, views, pairs = [], [], []
    previous = {}
    for stage in meta["stages"]:
        path = src / stage["file"]
        if path.parent != src or sha(path) != stage["sha256"]:
            raise ValueError("Corrupt pose snapshot")
        with np.load(path, allow_pickle=False) as data:
            R, C = data["Rc"], data["Cc"]
        source = stage["pose_source"]
        if source not in previous:
            previous[source] = evaluate(names, meta["views"], R, C, gt)
        score, details, adj = previous[source]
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
            units="reference units" if gt else meta["units"],
            gt_checksum=sha(Path(gt_path) / "images.bin") if gt else None,
            stages=stages,
            views=views,
            adjacent=pairs,
        ),
    )
    return stages

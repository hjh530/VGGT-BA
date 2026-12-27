"""COLMAP export with independent round-trip and observation ownership checks."""

import numpy as np
from PIL import Image

from utils import colmap
from .scene import calibration, rows


def read_checked(path):
    cameras, images, points = colmap.read_model(str(path), ext=".bin")
    if not points or len(images) < 2 or len({im.name for im in images.values()}) != len(images):
        raise ValueError("Empty or ambiguous sparse model")
    for c in cameras.values():
        calibration(c)
    count = 0
    for image in images.values():
        if (
            image.camera_id not in cameras
            or not np.isfinite(image.xys).all()
            or not np.isfinite(image.tvec).all()
            or not np.isclose(np.linalg.norm(image.qvec), 1.0)
        ):
            raise ValueError("Invalid camera or image")
        count += np.count_nonzero(image.point3D_ids != -1)
    for pid, p in points.items():
        if (
            not len(p.image_ids)
            or len(set(p.image_ids)) != len(p.image_ids)
            or len(p.point2D_idxs) != len(p.image_ids)
            or not np.isfinite(p.xyz).all()
            or not np.isfinite(p.error)
        ):
            raise ValueError("Invalid point")
        for iid, idx in zip(p.image_ids, p.point2D_idxs):
            if (
                iid not in images
                or not 0 <= idx < len(images[iid].xys)
                or images[iid].point3D_ids[idx] != pid
            ):
                raise ValueError("Broken observation reference")
            count -= 1
    if count:
        raise ValueError("Missing point references")
    return cameras, images, points


def export(scene, R, C, X, tracks, out, color):
    rc, cc = scene.camera_poses(R, C)
    t = -rows(rc, cc)
    if not len(X) or len(X) != len(tracks):
        raise ValueError("No valid structure for export")
    images, points = {}, {}
    by_view = [[] for _ in scene.names]
    for p, tr in enumerate(tracks):
        if len(tr) < 3:
            raise ValueError("Short track at export")
        for v, f in tr:
            by_view[v].append((f, p))
    error = np.zeros(len(X))
    rgb = np.zeros((len(X), 3))
    links = [[] for _ in tracks]
    for i, obs in enumerate(by_view):
        iid = int(scene.ids[i])
        if len({f for f, _ in obs}) != len(obs):
            raise ValueError("Duplicate feature owner")
        if not obs and not scene.rig:
            raise ValueError(f"No final support for {scene.names[i]}")
        f, p = np.asarray(obs, int).reshape(-1, 2).T
        uv = scene.kp[i][f]
        xyz = (X[p] - cc[i]) @ rc[i].T
        if np.any(xyz[:, 2] <= 0):
            raise ValueError("Nonpositive depth at export")
        error[p] += np.linalg.norm(scene.project(i, xyz) - uv, axis=1)
        if color and len(uv):
            with Image.open(scene.paths[i]) as im:
                x, y = np.floor(uv).astype(int).T
                rgb[p] += np.asarray(im.convert("RGB"))[y, x]
        for idx, k in enumerate(p):
            links[k].append((iid, idx))
        images[iid] = colmap.Image(
            iid, colmap.rotmat2qvec(rc[i]), t[i], scene.cam_ids[i], scene.names[i], uv, p + 1
        )
    for p, link in enumerate(links):
        ids, indices = np.array(link).T
        c = rgb[p] / len(ids) if color else np.full(3, 128)
        points[p + 1] = colmap.Point3D(
            p + 1, X[p], c.astype(np.uint8), error[p] / len(ids), ids, indices
        )
    colmap.write_model(scene.cameras, images, points, str(out), ext=".bin")
    cams, ims, pts = read_checked(out)
    if len(pts) != len(points) or set(ims) != set(images):
        raise ValueError("Model lost IDs during round-trip")
    for cid, c in scene.cameras.items():
        if cams[cid].model != c.model or not np.array_equal(cams[cid].params, c.params):
            raise ValueError("Calibration changed on export")
    return dict(images=len(ims), points=len(pts), validated=True)

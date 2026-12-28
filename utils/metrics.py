"""Quantitative VGGT-X style AUC metrics — with proper Umeyama pre-alignment."""

from pathlib import Path
import torch
import numpy as np
import utils.colmap as colmap_utils


def load_vggt(npz_path):
    """Use the same image order as BA, including PNG and subsampled sequences."""
    with np.load(npz_path) as predictions:
        ext = predictions["extrinsics"][0]
        if "image_names" in predictions:
            names = [str(name) for name in predictions["image_names"]]
        else:
            # Older predictions only specified a directory of sorted JPEGs.
            images = Path(npz_path).parent / "images"
            names = sorted(p.name for p in images.glob("*.[jJ][pP][gG]"))
    if len(names) != len(ext) or len(set(names)) != len(names):
        raise ValueError("Expected one unique image name per predicted pose")
    return {name: (pose[:3, :3], pose[:3, 3]) for name, pose in zip(names, ext)}


def read_se3(path):
    cameras, images, _ = colmap_utils.read_model(path, ext=".bin")
    items = sorted(images.items(), key=lambda x: x[1].name)
    se3 = []
    for _, img in items:
        R = colmap_utils.qvec2rotmat(img.qvec)
        t = img.tvec.reshape(3)
        m = np.eye(4)
        m[:3, :3] = R
        m[:3, 3] = t
        se3.append(m)
    return np.stack(se3)


def similarity(src, dst, with_scale=True, *, return_rank=False):
    """Fit a proper 3D similarity. Rank one fixes only the line direction."""
    src, dst = (np.asarray(a, np.float64) for a in (src, dst))
    if src.shape != dst.shape or src.ndim != 2 or len(src) < 2 or src.shape[1:] != (3,):
        raise ValueError("Need matching Nx3 centers")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Nonfinite centers")
    x, y = src - src.mean(0), dst - dst.mean(0)
    vx, vy = (np.mean(np.sum(a * a, axis=1)) for a in (x, y))
    if not np.isfinite([vx, vy]).all() or min(vx, vy) <= 1e-24:
        raise ValueError("No observable baseline for alignment")
    covariance = y.T @ x / len(x)
    if not np.isfinite(covariance).all():
        raise ValueError("Nonfinite cross covariance")
    u, d, vt = np.linalg.svd(covariance)
    rank = int(np.count_nonzero(d > 1e-12 * np.sqrt(vx) * np.sqrt(vy)))
    if not rank:
        raise ValueError("Zero cross covariance")
    sign = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rot = (u * sign) @ vt
    scale = (d @ sign) / vx if with_scale else 1.0
    shift = dst.mean(0) - scale * (rot @ src.mean(0))
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(shift).all():
        raise ValueError("Invalid similarity transform")
    if return_rank:
        return scale, rot, shift, rank
    return scale, rot, shift


def umeyama(X, Y):
    """Compatibility with column-major callers."""
    return similarity(np.asarray(X).T, np.asarray(Y).T)


def angle_deg(rot):
    # atan2 is well conditioned at both 0 and pi.
    skew = rot - rot.swapaxes(-1, -2)
    return np.degrees(
        np.arctan2(
            np.linalg.norm(skew, axis=(-2, -1)) / np.sqrt(2), rot.trace(axis1=-2, axis2=-1) - 1.0
        )
    )


def relative(T, i, j):
    r = T[j, :3, :3] @ T[i, :3, :3].transpose(0, 2, 1)
    return r, T[j, :3, 3] - (r @ T[i, :3, 3, None])[..., 0]


def iter_metric_blocks(pred_se3, gt_se3, *, source_block=32, target_block=512):
    """Yield flat source-major indices, RRE, unfiltered RTE and direction mask.

    Both axes are bounded. Diagonal pairs are excluded from the flat indices.
    The caller may reduce each block immediately or scatter it into full arrays.
    """
    p, g = [
        np.asarray(a.detach().cpu() if torch.is_tensor(a) else a, np.float64)
        for a in (pred_se3, gt_se3)
    ]
    if len(p) != len(g) or not np.isfinite(p).all() or not np.isfinite(g).all():
        raise ValueError("Invalid pose arrays")
    n = len(p)
    if not n:
        raise ValueError("No common poses")
    if min(source_block, target_block) < 1:
        raise ValueError("Pose block dimensions must be positive")
    for a in range(0, n, source_block):
        rows = np.arange(a, min(n, a + source_block))
        for b in range(0, n, target_block):
            cols = np.arange(b, min(n, b + target_block))
            i, j = np.nonzero(rows[:, None] != cols)
            i += a
            j += b
            rp, tp = relative(p, i, j)
            rg, tg = relative(g, i, j)
            re = angle_deg(rp @ rg.transpose(0, 2, 1))
            valid = (np.linalg.norm(tp, axis=1) > 1e-12) & (np.linalg.norm(tg, axis=1) > 1e-12)
            te = np.degrees(np.arctan2(np.linalg.norm(np.cross(tp, tg), axis=1), (tp * tg).sum(1)))
            yield i * (n - 1) + j - (j > i), re, te, valid


def compute_metrics(pred_se3, gt_se3, *, return_mask=False):
    """Directed W2C errors. Mask indexes the rotation array, before filtering."""
    n = len(pred_se3)
    re = np.empty(n * (n - 1))
    te = np.empty_like(re)
    mask = np.empty(len(re), bool)
    for idx, r, t, valid in iter_metric_blocks(pred_se3, gt_se3):
        re[idx], te[idx], mask[idx] = r, t, valid
    if return_mask:
        return re, te[mask], mask
    if not mask.all():
        print(f"Skipped {np.count_nonzero(~mask)} zero-baseline directions")
    return re, te[mask]


def evaluate_one(pred, gt, label):
    """Compute and print metrics for a single prediction."""
    N = len(pred)
    # Align with Umeyama
    c_pred = -np.einsum("aij,aj->ai", pred[:, :3, :3].transpose(0, 2, 1), pred[:, :3, 3])
    c_gt = -np.einsum("aij,aj->ai", gt[:, :3, :3].transpose(0, 2, 1), gt[:, :3, 3])
    s, R_u, t_u = umeyama(c_pred.T, c_gt.T)
    pred_aligned = np.zeros_like(pred)
    for i in range(N):
        c_new = s * (R_u @ c_pred[i]) + t_u.flatten()
        R_new = pred[i, :3, :3] @ R_u.T
        t_new = -R_new @ c_new
        pred_aligned[i, :3, :3] = R_new
        pred_aligned[i, :3, 3] = t_new

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r_err, t_err, valid = compute_metrics(
        torch.tensor(pred_aligned, dtype=torch.float64, device=device),
        torch.tensor(gt, dtype=torch.float64, device=device),
        return_mask=True,
    )

    print(f"\n=== {label} ({N} cameras, Umeyama s={s:.2f}x) ===")
    print(f"  Rel Rot Error:  {r_err.mean():8.2f}° mean")
    print(f"  Rel Trans Error:{t_err.mean():8.2f}° mean")
    print(f"  R_acc@5°:       {(r_err < 5).mean() * 100:8.1f}%")
    print(f"  R_acc@15°:      {(r_err < 15).mean() * 100:8.1f}%")
    print(f"  T_acc@5°:       {(t_err < 5).mean() * 100:8.1f}%")
    print(f"  T_acc@15°:      {(t_err < 15).mean() * 100:8.1f}%")
    for tag, err in [
        ("Rotation", r_err),
        ("Translation", t_err),
        ("Combined (max)", np.maximum(r_err[valid], t_err)),
    ]:
        bins = np.arange(31)
        hist, _ = np.histogram(err, bins=bins)
        auc = np.cumsum(hist / len(err)).mean()
        print(f"  AUC@30°({tag:15s}): {auc:8.4f}")
    return r_err, t_err


def main():
    gt = read_se3("input/test/sparse/1")
    vggt = read_se3("input/test/sparse/0")
    ga = read_se3("output/sparse/0")

    r_v, t_v = evaluate_one(vggt, gt, "VGGT (sparse/0)")
    r_g, t_g = evaluate_one(ga, gt, "GA optimized (output/sparse/0)")

    print("\n=== Summary ===")
    print(
        f"  Rot: VGGT={r_v.mean():.1f}° → GA={r_g.mean():.1f}° (Δ={r_g.mean() - r_v.mean():+.1f}°)"
    )
    print(
        f"  Trans: VGGT={t_v.mean():.1f}° → GA={t_g.mean():.1f}° (Δ={t_g.mean() - t_v.mean():+.1f}°)"
    )
    print(
        f"  AUC rot: VGGT={np.cumsum(np.histogram(r_v, bins=np.arange(31))[0] / len(r_v)).mean():.4f} → "
        f"GA={np.cumsum(np.histogram(r_g, bins=np.arange(31))[0] / len(r_g)).mean():.4f}"
    )


if __name__ == "__main__":
    main()

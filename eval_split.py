"""Evaluate air and ground trajectories separately with independent Umeyama alignment."""
import numpy as np, sys
from pathlib import Path
import utils.colmap as colmap_utils

def camera_center(R, t): return -(R.T @ t)

def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / src.shape[0]
    u, s, vh = np.linalg.svd(cov)
    c = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vh) < 0: c[-1, -1] = -1
    R = u @ c @ vh
    scale = np.trace(np.diag(s) @ c) / np.mean(np.sum(sc**2, 1))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t

def load_poses(path):
    try:
        _, images, _ = colmap_utils.read_model(path, ext='.bin')
        poses = {}
        for img in images.values():
            R = colmap_utils.qvec2rotmat(img.qvec)
            poses[img.name] = (R, np.asarray(img.tvec, dtype=np.float64))
        if poses: return poses
    except: pass
    import pycolmap
    r = pycolmap.Reconstruction(); r.read_binary(path)
    poses = {}
    for iid in range(1, r.num_images() + 1):
        if r.exists_image(iid) and r.image(iid).has_pose:
            cfw = r.image(iid).cam_from_world()
            poses[r.image(iid).name] = (cfw.rotation.matrix(), cfw.translation)
    return poses

def evaluate(label, pred_se3, gt_se3):
    """Compute ATE, RRE, RTE for aligned poses."""
    c_pred = np.array([camera_center(M[:3,:3], M[:3,3]) for M in pred_se3])
    c_gt   = np.array([camera_center(M[:3,:3], M[:3,3]) for M in gt_se3])
    s, Ru, tu = umeyama(c_pred, c_gt)
    c_aligned = (s * (Ru @ c_pred.T)).T + tu
    ate = np.sqrt(np.mean(np.linalg.norm(c_aligned - c_gt, axis=1)**2))

    # RRE, RTE for all pairs
    N = len(pred_se3)
    i1, i2 = np.triu_indices(N, k=1)

    def closed_form_inv(se3):
        R = se3[:,:3,:3]; T = se3[:,:3,3:4]
        Rt = R.transpose(0,2,1)
        return np.concatenate([Rt, -Rt @ T], axis=2)

    def so3_angle(R):
        trace = R[:,0,0] + R[:,1,1] + R[:,2,2]
        return np.arccos(np.clip((trace - 1) * 0.5, -1 + 1e-7, 1 - 1e-7))

    # Align pred to GT via Umeyama
    pred_aligned = np.zeros_like(pred_se3)
    for i in range(N):
        c_new = s * (Ru @ c_pred[i]) + tu
        R_new = pred_se3[i,:3,:3] @ Ru.T
        pred_aligned[i,:3,:3] = R_new
        pred_aligned[i,:3,3] = -R_new @ c_new

    rel_gt_fw = closed_form_inv(gt_se3[i1]) @ gt_se3[i2]
    rel_pred_fw = closed_form_inv(pred_aligned[i1]) @ pred_aligned[i2]
    rel_gt_bw = closed_form_inv(gt_se3[i2]) @ gt_se3[i1]
    rel_pred_bw = closed_form_inv(pred_aligned[i2]) @ pred_aligned[i1]

    rel_gt = np.concatenate([rel_gt_fw, rel_gt_bw])
    rel_pred = np.concatenate([rel_pred_fw, rel_pred_bw])

    R_pred_rel = rel_pred[:,:3,:3] @ rel_gt[:,:3,:3].transpose(0,2,1)
    r_err = so3_angle(R_pred_rel) * 180 / np.pi

    t_pred = rel_pred[:,:3,3]; t_gt = rel_gt[:,:3,3]
    t_pred = t_pred / (np.linalg.norm(t_pred, axis=1, keepdims=True) + 1e-12)
    t_gt   = t_gt   / (np.linalg.norm(t_gt,   axis=1, keepdims=True) + 1e-12)
    t_err = np.arccos(np.clip(np.sum(t_pred * t_gt, axis=1), -1, 1)) * 180 / np.pi

    def recall(err, th): return (err < th).mean() * 100
    def auc(err, mx):
        bins = np.arange(int(mx) + 1)
        hist, _ = np.histogram(err, bins=bins)
        return np.cumsum(hist / len(err)).mean()

    print(f'\n{"="*55}')
    print(f'  {label} ({N} frames, s={s:.3f})')
    print(f'{"="*55}')
    print(f'  ATE:          {ate:.4f} m')
    print(f'  RRE mean:     {r_err.mean():.2f}°')
    print(f'  RRE median:   {np.median(r_err):.2f}°')
    print(f'  RTE mean:     {t_err.mean():.2f}°')
    print(f'  RTE median:   {np.median(t_err):.2f}°')
    print(f'  RRA@5/15/30°: {recall(r_err,5):.1f}% / {recall(r_err,15):.1f}% / {recall(r_err,30):.1f}%')
    print(f'  RTA@5/15/30°: {recall(t_err,5):.1f}% / {recall(t_err,15):.1f}% / {recall(t_err,30):.1f}%')
    print(f'  AUC@5° R/T:   {auc(r_err,5):.4f} / {auc(t_err,5):.4f}')
    print(f'  AUC@30° R/T:  {auc(r_err,30):.4f} / {auc(t_err,30):.4f}')
    return ate

def main():
    scene = sys.argv[1] if len(sys.argv) > 1 else 'lib'
    gt = load_poses(f'input/{scene}/sparse/1')

    d = np.load(f'input/{scene}/predictions.npz'); ext = d['extrinsics'][0]
    img_dir = Path(f'input/{scene}') / 'images'
    names = sorted([p.name for p in img_dir.glob('*.[jJ][pP][gG]')])
    vggt = {}
    for i, n in enumerate(names):
        if i < len(ext): vggt[n] = (ext[i,:3,:3], ext[i,:3,3])

    ours = load_poses(f'output/{scene}/sparse/0')

    common = sorted(set(gt) & set(vggt) & set(ours))
    is_ground = np.array([n.startswith('Terr_') for n in common])

    def to_se3(poses_dict, names):
        se3 = np.zeros((len(names), 4, 4)); se3[:,3,3] = 1
        for i, n in enumerate(names):
            if n in poses_dict:
                R, t = poses_dict[n]; se3[i,:3,:3] = R; se3[i,:3,3] = t
        return se3

    gt_se3 = to_se3(gt, common)
    vggt_se3 = to_se3(vggt, common)
    ours_se3 = to_se3(ours, common)

    # Split
    air_i = np.where(~is_ground)[0]; gnd_i = np.where(is_ground)[0]
    air_names = [n for n in common if not n.startswith('Terr_')]
    gnd_names = [n for n in common if n.startswith('Terr_')]

    print(f"\nTotal: {len(common)} (Air={len(air_names)}, Ground={len(gnd_names)})")
    print(f"\n{'='*55}")
    print(f"  SEPARATE Umeyama per type (internal accuracy)")
    print(f"{'='*55}")

    evaluate('Ground → GT', ours_se3[gnd_i], gt_se3[gnd_i])
    evaluate('Air    → GT', ours_se3[air_i], gt_se3[air_i])
    evaluate('VGGT Ground → GT', vggt_se3[gnd_i], gt_se3[gnd_i])
    evaluate('VGGT Air    → GT', vggt_se3[air_i], gt_se3[air_i])


if __name__ == '__main__':
    main()

"""3D trajectory comparison: GT vs VGGT vs Ours, adapted from compare_colmap_trajectories."""
import argparse, os, sys, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import utils.colmap as colmap_utils
import pycolmap

sys.path.insert(0, os.path.dirname(__file__))


def camera_center_from_w2c(R, t):
    return -(R.T @ t)


def umeyama_alignment(src, dst):
    if src.shape != dst.shape:
        raise ValueError(f"Shape mismatch: {src.shape} vs {dst.shape}")
    mu_src = src.mean(axis=0); mu_dst = dst.mean(axis=0)
    src_centered = src - mu_src; dst_centered = dst - mu_dst
    cov = dst_centered.T @ src_centered / src.shape[0]
    u, singular_values, vh = np.linalg.svd(cov)
    correction = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vh) < 0: correction[-1, -1] = -1
    rotation = u @ correction @ vh
    var_src = np.mean(np.sum(src_centered ** 2, axis=1))
    scale = np.trace(np.diag(singular_values) @ correction) / var_src
    translation = mu_dst - scale * (rotation @ mu_src)
    return scale, rotation, translation


def apply_sim3(points, scale, rotation, translation):
    return (scale * (rotation @ points.T)).T + translation


def load_model(path):
    """Load COLMAP .bin or pycolmap format."""
    try:
        _, images, _ = colmap_utils.read_model(path, ext='.bin')
        poses = {}
        for img_id, img in images.items():
            R = colmap_utils.qvec2rotmat(img.qvec)
            t = np.asarray(img.tvec, dtype=np.float64)
            poses[img.name] = (R, t)
        return poses
    except Exception:
        r = pycolmap.Reconstruction(); r.read_binary(path)
        poses = {}
        for img_id in range(1, r.num_images() + 1):
            if r.exists_image(img_id) and r.image(img_id).has_pose:
                cfw = r.image(img_id).cam_from_world()
                poses[r.image(img_id).name] = (cfw.rotation.matrix(), cfw.translation)
        return poses


def load_vggt(npz_path):
    d = np.load(npz_path); ext = d['extrinsics'][0]
    # Need names — read from images directory
    img_dir = Path(npz_path).parent / 'images'
    names = sorted([p.name for p in img_dir.glob("*.[jJ][pP][gG]")])
    poses = {}
    for i, name in enumerate(names):
        if i < len(ext):
            poses[name] = (ext[i, :3, :3], ext[i, :3, 3])
    return poses


def save_plot(gt_centers, pred_centers, pred_aligned, gt_color, gt_label, pred_label, pred_color, out_path, ate_rmse):
    """2-panel plot: 3D + XY, solid lines, no histograms."""
    fig = plt.figure(figsize=(24, 10))

    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot(*gt_centers.T, color=gt_color, lw=2, label=gt_label)
    ax1.plot(*pred_aligned.T, color=pred_color, lw=2, label=pred_label)
    ax1.set_title(f'3D — {pred_label} vs {gt_label} (ATE={ate_rmse:.2f}m)'); ax1.legend(fontsize=10)

    ax2 = fig.add_subplot(122)
    ax2.plot(gt_centers[:, 0], gt_centers[:, 1], color=gt_color, lw=2, label=gt_label)
    ax2.plot(pred_aligned[:, 0], pred_aligned[:, 1], color=pred_color, lw=2, label=pred_label)
    ax2.scatter(gt_centers[0, 0], gt_centers[0, 1], c='green', s=100, marker='o', label='Start', zorder=5)
    ax2.scatter(gt_centers[-1, 0], gt_centers[-1, 1], c='purple', s=100, marker='s', label='End', zorder=5)
    ax2.set_title(f'XY — {pred_label} vs {gt_label} (ATE={ate_rmse:.2f}m)'); ax2.legend(fontsize=10); ax2.grid(alpha=0.3)
    ax2.axis('equal')

    fig.tight_layout(); fig.savefig(out_path, dpi=300, bbox_inches='tight'); plt.close(fig)
    print(f'  Saved {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', default='test')
    parser.add_argument('--sub', default='sparse')
    args = parser.parse_args()
    s = args.scene
    sub = args.sub

    gt_poses = load_model(f'input/{s}/sparse/1')
    vggt_poses = load_vggt(f'input/{s}/predictions.npz')
    ours_poses = load_model(f'output/{s}/{sub}/0')

    common = sorted(set(gt_poses) & set(vggt_poses) & set(ours_poses))
    print(f'Matched images: {len(common)}')

    def centers(poses, names):
        pts = []
        for n in names:
            R, t = poses[n]; pts.append(camera_center_from_w2c(R, t))
        return np.array(pts)

    cg = centers(gt_poses, common)
    cv = centers(vggt_poses, common)
    co = centers(ours_poses, common)

    # Align to GT
    sv, Rv, tv = umeyama_alignment(cv, cg)
    cv_a = apply_sim3(cv, sv, Rv, tv)
    so, Ro, to = umeyama_alignment(co, cg)
    co_a = apply_sim3(co, so, Ro, to)

    out = f'output/{s}/{sub}/0'
    ate_v = np.sqrt(np.mean(np.linalg.norm(cg - cv_a, axis=1)**2))
    ate_o = np.sqrt(np.mean(np.linalg.norm(cg - co_a, axis=1)**2))

    # GT=red, VGGT=blue, BA=green
    # GT=blue, VGGT=red, BA=green
    GT_COLOR = '#1f77b4'
    VGGT_COLOR = '#d62728'
    BA_COLOR = '#2ca02c'

    save_plot(cg, cv, cv_a, GT_COLOR, 'GT', 'VGGT', VGGT_COLOR, f'{out}/traj_gt_vggt.png', ate_v)
    save_plot(cg, co, co_a, GT_COLOR, 'GT', 'Ours',  BA_COLOR,  f'{out}/traj_gt_ours.png', ate_o)

    # VGGT vs BA (aligned to each other)
    svb, Rvb, tvb = umeyama_alignment(cv, co)
    cv_b = apply_sim3(cv, svb, Rvb, tvb)
    ate_vb = np.sqrt(np.mean(np.linalg.norm(cv_b - co, axis=1)**2))
    save_plot(co, cv, cv_b, BA_COLOR, 'Ours', 'VGGT', VGGT_COLOR, f'{out}/traj_vggt_ours.png', ate_vb)

    # 3-way plot — all dashed
    fig = plt.figure(figsize=(24, 10))
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot(*cg.T, color=GT_COLOR, lw=2, ls=(0, (5, 3)), label='GT')
    ax1.plot(*cv_a.T, color=VGGT_COLOR, lw=2, ls=(0, (3, 2)), label='VGGT')
    ax1.plot(*co_a.T, color=BA_COLOR, lw=2, ls='--', label='Ours')
    ax1.set_title('3D: GT vs VGGT vs Ours'); ax1.legend(fontsize=10)

    ax2 = fig.add_subplot(122)
    ax2.plot(cg[:, 0], cg[:, 1], color=GT_COLOR, lw=2, ls=(0, (5, 3)), label='GT')
    ax2.plot(cv_a[:, 0], cv_a[:, 1], color=VGGT_COLOR, lw=2, ls=(0, (3, 2)), label='VGGT')
    ax2.plot(co_a[:, 0], co_a[:, 1], color=BA_COLOR, lw=2, ls='--', label='Ours')
    ax2.scatter(cg[0, 0], cg[0, 1], c='green', s=120, marker='o', label='Start', zorder=5)
    ax2.scatter(cg[-1, 0], cg[-1, 1], c='purple', s=120, marker='s', label='End', zorder=5)
    ax2.set_title('XY: GT vs VGGT vs Ours'); ax2.legend(fontsize=10); ax2.grid(alpha=0.3)
    ax2.axis('equal')

    fig.tight_layout(); fig.savefig(f'{out}/traj_all.png', dpi=300, bbox_inches='tight'); plt.close(fig)
    print(f'Saved {out}/traj_all.png')
    print(f'VGGT ATE={ate_v:.2f}m, Ours ATE={ate_o:.2f}m')


if __name__ == '__main__':
    main()

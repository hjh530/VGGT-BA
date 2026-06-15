"""Plot air vs ground trajectories separately: GT, VGGT, and BA results."""
import argparse, os, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import utils.colmap as colmap_utils

def camera_center(R, t):
    return -(R.T @ t)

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

def load_model(path):
    try:
        _, images, _ = colmap_utils.read_model(path, ext='.bin')
        poses = {}
        for img in images.values():
            R = colmap_utils.qvec2rotmat(img.qvec)
            poses[img.name] = (R, np.asarray(img.tvec, dtype=np.float64))
        return poses
    except:
        import pycolmap
        r = pycolmap.Reconstruction(); r.read_binary(path)
        poses = {}
        for iid in range(1, r.num_images() + 1):
            if r.exists_image(iid) and r.image(iid).has_pose:
                cfw = r.image(iid).cam_from_world()
                poses[r.image(iid).name] = (cfw.rotation.matrix(), cfw.translation)
        return poses

def load_vggt(npz_path):
    d = np.load(npz_path); ext = d['extrinsics'][0]
    img_dir = Path(npz_path).parent / 'images'
    names = sorted([p.name for p in img_dir.glob("*.[jJ][pP][gG]")])
    poses = {}
    for i, name in enumerate(names):
        if i < len(ext): poses[name] = (ext[i,:3,:3], ext[i,:3,3])
    return poses

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', default='lib')
    args = parser.parse_args()
    s = args.scene

    gt = load_model(f'input/{s}/sparse/1')
    vggt = load_vggt(f'input/{s}/predictions.npz')
    ours = load_model(f'output/{s}/sparse/0')

    common = sorted(set(gt) & set(vggt) & set(ours))
    is_ground = np.array([n.startswith('Terr_') for n in common])

    def centers(poses, names):
        return np.array([camera_center(*poses[n]) for n in names])

    cg = centers(gt, common)
    cv = centers(vggt, common)
    co = centers(ours, common)

    # Umeyama alignment
    sv, Rv, tv = umeyama(cv, cg)
    cv_a = (sv * (Rv @ cv.T)).T + tv
    so, Ro, to = umeyama(co, cg)
    co_a = (so * (Ro @ co.T)).T + to

    air_mask = ~is_ground
    gnd_mask = is_ground

    out_dir = f'output/{s}/sparse/0'
    colors_a = np.linspace(0, 1, air_mask.sum())

    # ---- Plot 1: Air-only ----
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    ax = axes[0]; ax.set_title(f'Air frames ({air_mask.sum()}) - 3D'); ax = fig.add_subplot(121, projection='3d')
    ax.plot(*cg[air_mask].T, 'o-', color='#1f77b4', ms=3, lw=1.5, label='GT')
    ax.plot(*cv_a[air_mask].T, 'o-', color='#d62728', ms=2, lw=1, label='VGGT', alpha=0.7)
    ax.plot(*co_a[air_mask].T, 'o-', color='#2ca02c', ms=2, lw=1, label='Ours', alpha=0.7)
    ax.legend(fontsize=9); ax.set_title('Air frames - 3D Trajectory')

    ax = axes[1]; ax.plot(cg[air_mask,0], cg[air_mask,1], 'o-', color='#1f77b4', ms=3, lw=1.5, label='GT')
    ax.plot(cv_a[air_mask,0], cv_a[air_mask,1], 'o-', color='#d62728', ms=2, lw=1, label='VGGT', alpha=0.7)
    ax.plot(co_a[air_mask,0], co_a[air_mask,1], 'o-', color='#2ca02c', ms=2, lw=1, label='Ours', alpha=0.7)
    ax.legend(fontsize=9); ax.set_title('Air frames - Top View (XY)'); ax.axis('equal'); ax.grid(alpha=0.3)

    fig.suptitle(f'Air Camera Trajectory ({s})', fontsize=14, fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{out_dir}/traj_air.png', dpi=200, bbox_inches='tight'); plt.close()
    print(f'Saved {out_dir}/traj_air.png')

    # ---- Plot 2: Ground-only ----
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    ax = fig.add_subplot(121, projection='3d')
    ax.plot(*cg[gnd_mask].T, 'o-', color='#1f77b4', ms=3, lw=1.5, label='GT')
    ax.plot(*cv_a[gnd_mask].T, 'o-', color='#d62728', ms=2, lw=1, label='VGGT', alpha=0.7)
    ax.plot(*co_a[gnd_mask].T, 'o-', color='#2ca02c', ms=2, lw=1, label='Ours', alpha=0.7)
    ax.legend(fontsize=9); ax.set_title(f'Ground frames ({gnd_mask.sum()}) - 3D')

    ax = axes[1]; ax.plot(cg[gnd_mask,0], cg[gnd_mask,1], 'o-', color='#1f77b4', ms=3, lw=1.5, label='GT')
    ax.plot(cv_a[gnd_mask,0], cv_a[gnd_mask,1], 'o-', color='#d62728', ms=2, lw=1, label='VGGT', alpha=0.7)
    ax.plot(co_a[gnd_mask,0], co_a[gnd_mask,1], 'o-', color='#2ca02c', ms=2, lw=1, label='Ours', alpha=0.7)
    ax.legend(fontsize=9); ax.set_title('Ground frames - Top View (XY)'); ax.axis('equal'); ax.grid(alpha=0.3)

    fig.suptitle(f'Ground Camera Trajectory ({s})', fontsize=14, fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{out_dir}/traj_gnd.png', dpi=200, bbox_inches='tight'); plt.close()
    print(f'Saved {out_dir}/traj_gnd.png')

    # Plot 3: Air + Ground on same 3D (split by type)
    fig = plt.figure(figsize=(24, 8))
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.plot(*cg[air_mask].T, 'o-', color='#1f77b4', ms=2, lw=1, label=f'GT Air ({air_mask.sum()})')
    ax1.plot(*cg[gnd_mask].T, 'o-', color='#ff7f0e', ms=2, lw=1, label=f'GT Gnd ({gnd_mask.sum()})')
    ax1.plot(*co_a[air_mask].T, 'o-', color='#2ca02c', ms=2, lw=1, alpha=0.5, label=f'GA Air')
    ax1.plot(*co_a[gnd_mask].T, 'o-', color='#d62728', ms=2, lw=1, alpha=0.5, label=f'GA Gnd')
    ax1.legend(fontsize=7); ax1.set_title('GA Optimized')

    ax2 = fig.add_subplot(132, projection='3d')
    ax2.plot(*cg[air_mask].T, 'o-', color='#1f77b4', ms=2, lw=1, label=f'GT Air')
    ax2.plot(*cg[gnd_mask].T, 'o-', color='#ff7f0e', ms=2, lw=1, label=f'GT Gnd')
    ax2.plot(*cv_a[air_mask].T, 'o-', color='#2ca02c', ms=2, lw=1, alpha=0.5, label=f'VGGT Air')
    ax2.plot(*cv_a[gnd_mask].T, 'o-', color='#d62728', ms=2, lw=1, alpha=0.5, label=f'VGGT Gnd')
    ax2.legend(fontsize=7); ax2.set_title('VGGT')

    ax3 = fig.add_subplot(133, projection='3d')
    ax3.plot(*cg[air_mask].T, 'o-', color='#1f77b4', ms=2, lw=1, label=f'GT Air')
    ax3.plot(*cg[gnd_mask].T, 'o-', color='#ff7f0e', ms=2, lw=1, label=f'GT Gnd')
    ax3.legend(fontsize=7); ax3.set_title('GT')

    ate_a = np.sqrt(np.mean(np.linalg.norm(co_a[air_mask] - cg[air_mask], axis=1)**2))
    ate_g = np.sqrt(np.mean(np.linalg.norm(co_a[gnd_mask] - cg[gnd_mask], axis=1)**2))
    fig.suptitle(f'Air vs Ground Split - GA ATE: Air={ate_a:.3f}m, Gnd={ate_g:.3f}m', fontsize=14, fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{out_dir}/traj_split.png', dpi=200, bbox_inches='tight'); plt.close()
    print(f'Saved {out_dir}/traj_split.png (Air ATE={ate_a:.3f}m, Gnd ATE={ate_g:.3f}m)')


if __name__ == '__main__':
    main()

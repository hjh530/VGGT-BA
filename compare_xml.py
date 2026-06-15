"""Compare Metashape XML poses with VGGT-BA results."""
import xml.etree.ElementTree as ET, numpy as np, sys, os
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import utils.colmap as colmap_utils


def parse_metashape_xml(xml_path):
    """Extract camera poses from Metashape BlocksExchange XML."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Get image dimensions
    pg = root.find('.//Photogroup')
    w = int(pg.find('ImageDimensions/Width').text)
    h = int(pg.find('ImageDimensions/Height').text)

    # Get focal length in pixels
    fl_mm = float(pg.find('FocalLength').text)
    sensor_mm = float(pg.find('SensorSize').text)
    fx = fl_mm * w / sensor_mm
    fy = fx  # square pixels assumed

    poses = {}
    for photo in root.findall('.//Photo'):
        path = photo.find('ImagePath')
        if path is None: continue
        name = os.path.basename(path.text)
        # Map Ter XML names (IMG_xxxx.JPG) to data names (Terr_IMG_xxxx.JPG)
        if name.startswith('IMG_'):
            name = 'Terr_' + name
        pose = photo.find('Pose')
        if pose is None: continue
        rot_el = pose.find('Rotation')
        center_el = pose.find('Center')
        if rot_el is None or center_el is None: continue

        # Rotation matrix (row-major M_00..M_22)
        R = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                el = rot_el.find(f'M_{i}{j}')
                if el is not None: R[i, j] = float(el.text)
        # Center
        cx = float(center_el.find('x').text)
        cy = float(center_el.find('y').text)
        cz = float(center_el.find('z').text)
        C = np.array([cx, cy, cz])

        # COLMAP convention: cam_from_world = [R | t], where t = -R @ C
        t = -R @ C
        poses[name] = (R, t)

    return poses, fx, w, h


def cc(R, t): return -(R.T @ t)


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / len(sc)
    u, sv, vh = np.linalg.svd(cov)
    cm = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vh) < 0: cm[-1, -1] = -1
    R = u @ cm @ vh
    scale = np.trace(np.diag(sv) @ cm) / np.mean(np.sum(sc ** 2, 1))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def load_colmap_poses(path):
    _, imgs, _ = colmap_utils.read_model(path, ext='.bin')
    return {img.name: (colmap_utils.qvec2rotmat(img.qvec), np.asarray(img.tvec))
            for img in imgs.values()}


if __name__ == '__main__':
    scene = sys.argv[1] if len(sys.argv) > 1 else 'input/lib'

    # Parse both XML files
    uav_poses, fx_uav, _, _ = parse_metashape_xml(f'{scene}/SWJTU-LIB-UAV.xml')
    ter_poses, fx_ter, _, _ = parse_metashape_xml(f'{scene}/SWJTU-LIB-Ter.xml')
    xml_poses = {**uav_poses, **ter_poses}
    print(f"XML: {len(xml_poses)} poses (UAV={len(uav_poses)}, Ter={len(ter_poses)})")
    print(f"  UAV fx={fx_uav:.1f}, Ter fx={fx_ter:.1f}")

    # Load our BA result
    ba_poses = load_colmap_poses(f'output/{Path(scene).name}/sparse/0')
    print(f"BA: {len(ba_poses)} poses")

    # Load COLMAP GT (sparse/1)
    col_poses = load_colmap_poses(f'{scene}/sparse/1')
    print(f"COLMAP: {len(col_poses)} poses")

    # Compare common frames
    common = sorted(set(xml_poses) & set(ba_poses))
    air = [n for n in common if not n.startswith('Terr_')]
    gnd = [n for n in common if n.startswith('Terr_')]
    print(f"\nCommon: {len(common)} (Air={len(air)}, Ground={len(gnd)})")

    # Per-type ATE
    scene_name = Path(scene).name if '/' in scene else scene
    out_dir = f'output/{scene_name}/sparse/0'
    for label, names in [('Air', air), ('Ground', gnd), ('All', common)]:
        if len(names) < 2:
            print(f"{label}: {len(names)} frames, skipping")
            continue
        c_xml = np.array([cc(*xml_poses[n]) for n in names])
        c_ba = np.array([cc(*ba_poses[n]) for n in names])
        s, R, t = umeyama(c_ba, c_xml)
        c_aligned = (s * (R @ c_ba.T)).T + t
        ate = np.sqrt(np.mean(np.linalg.norm(c_aligned - c_xml, axis=1) ** 2))
        print(f"{label}: {len(names)} frames, ATE={ate:.4f}m (scale={s:.3f})")

        # Plot per-type trajectory
        if label == 'All': continue
        fig = plt.figure(figsize=(28, 12))
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        ax1.plot(*c_xml.T, 'o-', color='#1f77b4', ms=5, lw=2.5, label=f'Metashape ({len(names)} frames)')
        ax1.plot(*c_aligned.T, 'o-', color='#2ca02c', ms=4, lw=2.5, alpha=0.85, label=f'BA (ATE={ate:.3f}m)')
        ax1.legend(fontsize=12); ax1.set_title(f'{label} — 3D', fontweight='bold'); ax1.view_init(elev=22, azim=-55)
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.plot(c_xml[:, 0], c_xml[:, 1], 'o-', color='#1f77b4', ms=4, lw=2.5, label='Metashape')
        ax2.plot(c_aligned[:, 0], c_aligned[:, 1], 'o-', color='#2ca02c', ms=3, lw=2.5, alpha=0.85, label='BA')
        ax2.legend(fontsize=12); ax2.set_title(f'{label} — XY Top', fontweight='bold'); ax2.axis('equal'); ax2.grid(alpha=0.25)
        fig.suptitle(f'{label} — BA vs Metashape XML (ATE={ate:.4f}m)', fontsize=22, fontweight='bold')
        fig.tight_layout(pad=3)
        fn = f'{out_dir}/traj_xml_{label.lower()}.png'
        fig.savefig(fn, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  Saved {fn}")

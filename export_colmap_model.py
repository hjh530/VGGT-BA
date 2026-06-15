"""Export COLMAP model (VGGT poses + depth-based 3D points) without BA.
Output to output/lib/sparse/1 — can be opened in COLMAP for manual BA."""
import torch, numpy as np, os, sys, sqlite3
from pathlib import Path
from collections import defaultdict, Counter
from tqdm import tqdm
import torch.nn.functional as F
import utils.colmap as colmap_utils
import pycolmap


def unproject(uv, d, K, R, t):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (uv[0] - cx) / fx * d
    y = (uv[1] - cy) / fy * d
    return R.T @ (np.array([x, y, d]) - t)


def main():
    try: sys.stdout.reconfigure(line_buffering=True)
    except: pass
    device = "cuda" if torch.cuda.is_available() else "cpu"
    np.random.seed(42)

    scene = 'input/lib'
    STAR_K = 20

    # 1. Load VGGT predictions
    npz_path = list(Path(scene).glob('*.npz'))[0]
    d = np.load(str(npz_path))
    depth_all = d['depth'][0, ..., 0]; conf_all = d['depth_conf'][0]
    ext_all = d['extrinsics'][0]; K_all = d['intrinsics'][0]
    img_names = [str(n) for n in d['image_names']]
    N, Hd, Wd = depth_all.shape
    is_ground = [n.startswith('Terr_') for n in img_names]
    old_is_gnd = is_ground[:]; old_N = N

    cameras_in, _, _ = colmap_utils.read_model(f'{scene}/sparse/0', ext='.bin')
    img_dir = Path(scene) / 'images'

    # 2. SP load
    sys.path.insert(0, '/mnt/hdd1/hjh/vggt-omega')
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from PIL import Image as PILImage
    SP_RES = 1600
    image_paths = [str(img_dir / name) for name in img_names]
    images_sp_tensor = load_and_preprocess_images(image_paths, image_resolution=SP_RES, mode="max_size", patch_size=16)
    _, _, Hsp, Wsp = images_sp_tensor.shape
    imgs_sp = [images_sp_tensor[i].mean(dim=0, keepdim=True).unsqueeze(0).float() for i in range(N)]
    del images_sp_tensor
    print(f"SP res: {Wsp}x{Hsp}")

    depth_t = torch.tensor(depth_all[:, None, :, :], dtype=torch.float32)
    depth_sp = F.interpolate(depth_t, size=(Hsp, Wsp), mode='bilinear', align_corners=False).squeeze(1).numpy()
    conf_t = torch.tensor(conf_all[:, None, :, :], dtype=torch.float32)
    conf_sp = F.interpolate(conf_t, size=(Hsp, Wsp), mode='bilinear', align_corners=False).squeeze(1).numpy()
    del depth_t, conf_t
    sx_sp = Wsp / Wd; sy_sp = Hsp / Hd
    K_sp = K_all.copy(); K_sp[:, 0, 0] *= sx_sp; K_sp[:, 0, 2] *= sx_sp; K_sp[:, 1, 1] *= sy_sp; K_sp[:, 1, 2] *= sy_sp

    # 3. SP extraction
    from lightglue.superpoint import SuperPoint as HLOC_SP
    ckpt = 'weights/sp_lg_100h.ckpt'
    sp_m = HLOC_SP({'max_num_keypoints': 8192, 'force_num_keypoints': True,
                    'detection_threshold': 0.0, 'nms_radius': 3, 'trainable': False}).eval().to(device)
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)
    if 'state_dict' in sd: sd = sd['state_dict']
    for k in list(sd.keys()):
        if k.startswith('model.'): del sd[k]
        elif k.startswith('superpoint.'): sd[k.replace('superpoint.', '', 1)] = sd.pop(k)
    sp_m.load_state_dict(sd, strict=False)

    sp_kp = [None] * N
    for i in range(N):
        with torch.no_grad():
            raw = sp_m({"image": imgs_sp[i].to(device)})
        kp = raw['keypoints'][0].cpu().numpy(); valid = kp[:, 0] >= 0; sp_kp[i] = kp[valid]
    del sp_m, imgs_sp

    # 4. Dedup
    RADIUS = 1.5; kp_store = {}; cam_cell = {}; dedup_map = {}
    for cam in range(N):
        for ki, uv in enumerate(sp_kp[cam]):
            cx, cy = int(uv[0] / RADIUS), int(uv[1] / RADIUS); found = None
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nk = (cam, cx + dx, cy + dy)
                    if nk in cam_cell and np.linalg.norm(uv - kp_store[cam_cell[nk]][1]) < RADIUS:
                        found = cam_cell[nk]; break
                if found is not None: break
            if found is None:
                kid = len(kp_store); kp_store[kid] = (cam, uv); cam_cell[(cam, cx, cy)] = kid; found = kid
            dedup_map[(cam, ki)] = found
    print(f"Dedup: {len(kp_store)} kp")

    # 5. Read from existing database
    db_path = f'output/{Path(scene).name}/sparse/0/database_all.db'
    print(f"\nReading from existing database: {db_path}")
    db = sqlite3.connect(db_path)
    MAX_IMG_ID = 2147483647

    ransac_matches = []
    for pair_id, rows, cols, blob in db.execute('SELECT pair_id, rows, cols, data FROM two_view_geometries'):
        if blob is None or rows == 0: continue
        inliers = np.frombuffer(blob, dtype=np.uint32).reshape(rows, cols)
        ci = int((pair_id // MAX_IMG_ID) - 1); cj = int((pair_id % MAX_IMG_ID) - 1)
        if ci < 0 or cj < 0 or ci >= old_N or cj >= old_N: continue
        for k in range(len(inliers)):
            ki_r, kj_r = int(inliers[k, 0]), int(inliers[k, 1])
            if (ci, ki_r) in dedup_map and (cj, kj_r) in dedup_map:
                ransac_matches.append((dedup_map[(ci, ki_r)], dedup_map[(cj, kj_r)], ci, cj))

    raw_match_data = {}
    for pair_id, rows, cols, blob in db.execute('SELECT pair_id, rows, cols, data FROM matches'):
        if blob is None or rows == 0: continue
        ci = int((pair_id // MAX_IMG_ID) - 1); cj = int((pair_id % MAX_IMG_ID) - 1)
        if ci < 0 or cj < 0 or ci >= old_N or cj >= old_N: continue
        raw = np.frombuffer(blob, dtype=np.uint32).reshape(rows, cols)
        raw_match_data[(ci, cj)] = raw
    db.close()

    existing = set()
    for _, _, ci, cj in ransac_matches: existing.add((min(ci, cj), max(ci, cj)))
    for (ci, cj), raw in raw_match_data.items():
        key = (min(ci, cj), max(ci, cj))
        if key in existing: continue
        for k in range(len(raw)):
            ki_r, kj_r = int(raw[k, 0]), int(raw[k, 1])
            if (ci, ki_r) in dedup_map and (cj, kj_r) in dedup_map:
                ransac_matches.append((dedup_map[(ci, ki_r)], dedup_map[(cj, kj_r)], ci, cj))
    print(f"Observations: {len(ransac_matches):,}")

    # 6. Angular filter
    img_orient = [PILImage.open(p).getexif().get(0x0112, 1) for p in image_paths]
    pair_obs = defaultdict(list)
    for ki, kj, ci, cj in ransac_matches: pair_obs[(ci, cj)].append((ki, kj))

    obs_pairs = []
    for (ci, cj), items in tqdm(pair_obs.items(), desc="Angular filter"):
        ki_list, kj_list = zip(*items)
        is_ga = (is_ground[ci] != is_ground[cj])
        if is_ga:
            for ki, kj in items: obs_pairs.append((ki, kj, ci, cj))
            continue
        is_o6 = (img_orient[ci] == 6 or img_orient[cj] == 6)
        tau = 10.0 if is_o6 else 1.0
        uvi_arr = np.array([kp_store[ki][1] for ki in ki_list]); uvj_arr = np.array([kp_store[kj][1] for kj in kj_list])
        n = len(ki_list)
        ui = np.round(uvi_arr[:, 0]).astype(int); vi = np.round(uvi_arr[:, 1]).astype(int)
        uj = np.round(uvj_arr[:, 0]).astype(int); vj = np.round(uvj_arr[:, 1]).astype(int)
        valid = (ui >= 0) & (ui < Wsp) & (vi >= 0) & (vi < Hsp) & (uj >= 0) & (uj < Wsp) & (vj >= 0) & (vj < Hsp)
        if not valid.any(): continue
        d_i = depth_sp[ci, vi, ui]; d_j = depth_sp[cj, vj, uj]
        valid &= (d_i > 0) & (d_j > 0)
        if not valid.any(): continue
        Ki, Kj = K_sp[ci], K_sp[cj]; Ri, Rj = ext_all[ci, :3, :3], ext_all[cj, :3, :3]
        ti, tj = ext_all[ci, :3, 3], ext_all[cj, :3, 3]
        K_inv_i, K_inv_j = np.linalg.inv(Ki), np.linalg.inv(Kj)
        cam_i = -Ri.T @ ti; cam_j = -Rj.T @ tj
        uv_h_i = np.stack([uvi_arr[:, 0] * d_i, uvi_arr[:, 1] * d_i, d_i], axis=1)
        X_i = np.einsum('ij,nj->ni', Ri.T, np.einsum('ij,nj->ni', K_inv_i, uv_h_i) - ti)
        r_proj = X_i - cam_j; r_proj /= np.linalg.norm(r_proj, axis=1, keepdims=True)
        uv_h_obs = np.stack([uvj_arr[:, 0], uvj_arr[:, 1], np.ones(n)], axis=1)
        r_obs = np.einsum('ij,nj->ni', Rj.T, np.einsum('ij,nj->ni', K_inv_j, uv_h_obs)); r_obs /= np.linalg.norm(r_obs, axis=1, keepdims=True)
        err_fwd = np.arccos(np.clip(np.sum(r_proj * r_obs, axis=1), -1, 1)) * 180 / np.pi
        uv_h_j = np.stack([uvj_arr[:, 0] * d_j, uvj_arr[:, 1] * d_j, d_j], axis=1)
        X_j = np.einsum('ij,nj->ni', Rj.T, np.einsum('ij,nj->ni', K_inv_j, uv_h_j) - tj)
        r_proj2 = X_j - cam_i; r_proj2 /= np.linalg.norm(r_proj2, axis=1, keepdims=True)
        uv_h_obs2 = np.stack([uvi_arr[:, 0], uvi_arr[:, 1], np.ones(n)], axis=1)
        r_obs2 = np.einsum('ij,nj->ni', Ri.T, np.einsum('ij,nj->ni', K_inv_i, uv_h_obs2)); r_obs2 /= np.linalg.norm(r_obs2, axis=1, keepdims=True)
        err_bwd = np.arccos(np.clip(np.sum(r_proj2 * r_obs2, axis=1), -1, 1)) * 180 / np.pi
        inlier = valid & (np.maximum(err_fwd, err_bwd) <= tau)
        for k in np.where(inlier)[0]: obs_pairs.append((ki_list[k], kj_list[k], ci, cj))

    if len(obs_pairs) == 0: print("No matches!"); return

    # 7. Camera-disjoint UF
    parent = {}; root_cams = {}
    def find(x):
        parent.setdefault(x, x); root_cams.setdefault(x, {kp_store[x][0]})
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union_if_disjoint(a, b):
        ra, rb = find(a), find(b)
        if ra == rb: return True
        cams_a = root_cams.setdefault(ra, set()); cams_b = root_cams.setdefault(rb, set())
        if cams_a & cams_b: return False
        parent[rb] = ra; cams_a |= cams_b; del root_cams[rb]
        return True

    for ki, kj, _, _ in obs_pairs: union_if_disjoint(ki, kj)
    all_nodes = set()
    for ki, kj, _, _ in obs_pairs: all_nodes.add(ki); all_nodes.add(kj)
    tracks = defaultdict(list)
    for kid in all_nodes: root = find(kid); cam, uv = kp_store[kid]; tracks[root].append((cam, uv))
    tracks = {k: v for k, v in tracks.items() if len(v) >= 3}
    print(f"Tracks: {len(tracks)}")

    # 8. 3D init — Depth weighted average + spread filter
    SPREAD_KEEP = 0.01; RANSAC_THRESH = 0.01; RANSAC_ITERS = 50; RANSAC_MIN_CLUSTER = 3

    track_data = {}
    n_kept = 0; n_split = 0; n_extra = 0; n_discarded = 0
    for tid, (root, obs_list) in enumerate(tqdm(tracks.items(), desc="3D init")):
        M = len(obs_list)
        cams = np.array([cam for cam, _ in obs_list]); uvs = np.array([uv for _, uv in obs_list])
        uv_int = np.round(uvs).astype(int); uv_int[:, 0] = uv_int[:, 0].clip(0, Wsp - 1); uv_int[:, 1] = uv_int[:, 1].clip(0, Hsp - 1)
        c_vals = conf_sp[cams, uv_int[:, 1], uv_int[:, 0]]; d_vals = depth_sp[cams, uv_int[:, 1], uv_int[:, 0]]
        valid = d_vals > 0
        if valid.sum() < RANSAC_MIN_CLUSTER: continue

        Xs = np.zeros((M, 3)); Xs[:] = np.nan
        for idx in range(M):
            if not valid[idx]: continue
            Ki = K_sp[cams[idx]]; Ri = ext_all[cams[idx], :3, :3]; ti = ext_all[cams[idx], :3, 3]
            Xs[idx] = unproject(uvs[idx], d_vals[idx], Ki, Ri, ti)

        Xs_valid = Xs[valid]; centroid = Xs_valid.mean(0)
        spread = np.sqrt(np.mean(np.linalg.norm(Xs_valid - centroid, axis=1)**2))

        if spread < SPREAD_KEEP:
            X_sum = np.zeros(3); C_sum = 0.0
            for idx in range(M):
                if not valid[idx]: continue
                X_sum += c_vals[idx] * Xs[idx]; C_sum += c_vals[idx]
            if C_sum > 0:
                track_data[tid] = {'X': X_sum / C_sum, 'C': C_sum / valid.sum(),
                                   'obs': [(cam, uv) for idx, (cam, uv) in enumerate(obs_list) if valid[idx]]}
            n_kept += 1; continue

        remaining = set(np.where(valid)[0]); sub_tracks = []
        while len(remaining) >= RANSAC_MIN_CLUSTER:
            rem_list = list(remaining); Xs_rem = Xs[rem_list]; best_inliers_local = []
            for _ in range(RANSAC_ITERS):
                s = np.random.choice(len(rem_list), min(3, len(rem_list)), replace=False)
                center = Xs_rem[s].mean(0)
                inliers = np.where(np.linalg.norm(Xs_rem - center, axis=1) < RANSAC_THRESH)[0]
                if len(inliers) > len(best_inliers_local): best_inliers_local = inliers
            if len(best_inliers_local) < RANSAC_MIN_CLUSTER: break
            cluster_idx = [rem_list[i] for i in best_inliers_local]
            sub_tracks.append(cluster_idx); remaining -= set(cluster_idx)

        if len(sub_tracks) == 0: n_discarded += 1; continue
        if len(sub_tracks) > 1: n_split += 1; n_extra += len(sub_tracks) - 1

        for si, cluster_idx in enumerate(sub_tracks):
            sub_tid = f"{tid}_{si}" if len(sub_tracks) > 1 else tid
            X_sum = np.zeros(3); C_sum = 0.0; sub_obs = []
            for idx in cluster_idx:
                X_sum += c_vals[idx] * Xs[idx]; C_sum += c_vals[idx]
                sub_obs.append((cams[idx], uvs[idx]))
            if C_sum > 0:
                track_data[sub_tid] = {'X': X_sum / C_sum, 'C': C_sum / len(cluster_idx), 'obs': sub_obs}

    print(f"Spread-based: {n_kept} kept, {n_split} split → +{n_extra}, {n_discarded} discarded")
    print(f"Total tracks: {len(track_data)}")

    # 9. Write COLMAP model (VGGT poses + depth 3D points, no BA)
    import tempfile, shutil
    tmp = tempfile.mkdtemp(prefix='export_')
    model_in = os.path.join(tmp, 'input'); os.makedirs(model_in)

    cam0_in = list(cameras_in.values())[0]
    sx2orig = cam0_in.width / Wsp; sy2orig = cam0_in.height / Hsp

    # Per-image intrinsics from VGGT (scaled to original resolution)
    K_orig = K_all.copy()
    K_orig[:, 0, 0] *= (cam0_in.width / Wd)   # fx: depth_res → original
    K_orig[:, 1, 1] *= (cam0_in.height / Hd)  # fy
    K_orig[:, 0, 2] *= (cam0_in.width / Wd)   # cx
    K_orig[:, 1, 2] *= (cam0_in.height / Hd)  # cy

    cams_out = {}
    for i in range(N):
        cid = i + 1
        fx = K_orig[i, 0, 0]; fy = K_orig[i, 1, 1]
        cx = K_orig[i, 0, 2]; cy = K_orig[i, 1, 2]
        cams_out[cid] = colmap_utils.Camera(id=cid, model=cam0_in.model,
                                             width=cam0_in.width, height=cam0_in.height,
                                             params=np.array([fx, fy, cx, cy], dtype=np.float64))

    img_xys = defaultdict(list); img_p3d_ids = defaultdict(list)
    pt_img_ids = defaultdict(list); pt_p2d_idxs = defaultdict(list)
    for pt_id, (tid, td) in enumerate(track_data.items()):
        pid = pt_id + 1
        for cam, uv in td['obs']:
            img_id = int(cam) + 1; p2d_idx = len(img_xys[img_id])
            img_xys[img_id].append(uv.astype(np.float64)); img_p3d_ids[img_id].append(pid)
            pt_img_ids[pid].append(img_id); pt_p2d_idxs[pid].append(p2d_idx)

    imgs_out = {}
    for img_id in range(1, N + 1):
        xys_raw = np.array(img_xys[img_id], dtype=np.float64) if img_xys[img_id] else np.zeros((0, 2))
        if len(xys_raw) > 0: xys_raw[:, 0] *= sx2orig; xys_raw[:, 1] *= sy2orig
        p3d_arr = np.array(img_p3d_ids[img_id], dtype=np.int64) if img_p3d_ids[img_id] else np.zeros(0, dtype=np.int64)
        i = img_id - 1; Ri = ext_all[i, :3, :3]; ti = ext_all[i, :3, 3]
        imgs_out[img_id] = colmap_utils.Image(id=img_id, qvec=colmap_utils.rotmat2qvec(Ri.astype(np.float64)),
                                               tvec=ti.astype(np.float64), camera_id=img_id,  # per-image camera
                                               name=img_names[i], xys=xys_raw, point3D_ids=p3d_arr)

    pts_out = {}
    for pt_id, (tid, td) in enumerate(track_data.items()):
        pid = pt_id + 1
        pts_out[pid] = colmap_utils.Point3D(id=pid, xyz=td['X'].astype(np.float64),
                                             rgb=np.array([128, 128, 128], dtype=np.uint8), error=np.float64(0.0),
                                             image_ids=np.array(pt_img_ids.get(pid, []), dtype=np.int32),
                                             point2D_idxs=np.array(pt_p2d_idxs.get(pid, []), dtype=np.int32))

    colmap_utils.write_cameras_binary(cams_out, os.path.join(model_in, 'cameras.bin'))
    colmap_utils.write_images_binary(imgs_out, os.path.join(model_in, 'images.bin'))
    colmap_utils.write_points3D_binary(pts_out, os.path.join(model_in, 'points3D.bin'))

    recon = pycolmap.Reconstruction(); recon.read_binary(model_in)
    out_dir = f'output/{Path(scene).name}/sparse/1'
    os.makedirs(out_dir, exist_ok=True)
    recon.write(out_dir)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nSaved to {out_dir}/ ({recon.num_points3D()} points, {recon.num_reg_images()} images)")
    print("Ready for COLMAP global BA.")


if __name__ == "__main__":
    main()

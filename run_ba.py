"""run_ba — VGGT pose + per-image intrinsics + camera-disjoint UF + Ceres BA."""
import torch, numpy as np, os, sys, sqlite3, argparse, tempfile, shutil
import json
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import torch.nn.functional as F
import utils.colmap as colmap_utils
from utils.feature_images import load_feature_images
from utils.pairs import MAX_PAIRS_PER_IMAGE, generate_pairs
import pycolmap


def load_raco_dedode_loma_frontend(device, *, mono_config=None):
    """RaCo grid detector with the official LoMa-R/DeDoDe-G pair."""
    import hashlib

    root = Path(__file__).resolve().parent
    matcher_weights = Path(os.environ.get('LOMA_R_WEIGHTS',
                           str(root / 'weights/loma_dedode/loma_R.pth')))
    expected_size = 757905869
    from utils.global_v2.raco_frontend import LOMA_WEIGHT_HASHES, SparseSampling
    if not matcher_weights.is_file():
        raise FileNotFoundError(f'Missing LoMa frontend weight: {matcher_weights}')
    if matcher_weights.stat().st_size != expected_size:
        raise ValueError(f'Incomplete LoMa-R weight: {matcher_weights} '
                         f'({matcher_weights.stat().st_size}/{expected_size} bytes)')
    checkpoints = Path(torch.hub.get_dir()) / 'checkpoints'
    raco_weights = root / 'weights/raco_aliked_lightglue/raco.pth'
    # LoMa-R constructs both DINOv2 and DaD, even when RaCo supplies all keypoints.
    expected = {
        matcher_weights: LOMA_WEIGHT_HASHES['loma_R.pth'],
        raco_weights: LOMA_WEIGHT_HASHES['raco.pth'],
        checkpoints / 'dinov2_vitl14_pretrain.pth': LOMA_WEIGHT_HASHES['dinov2_vitl14_pretrain.pth'],
        checkpoints / 'dad.pth': LOMA_WEIGHT_HASHES['dad.pth'],
    }
    for path, digest in expected.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing LoMa frontend weight: {path}')
        hasher = hashlib.sha256()
        with path.open('rb') as weight_file:
            for chunk in iter(lambda: weight_file.read(1024 * 1024), b''):
                hasher.update(chunk)
        if hasher.hexdigest() != digest:
            raise ValueError(f'Unexpected SHA256 for {path}')

    sys.path.insert(0, str(root / 'third_party/LoMa/src'))
    sys.path.insert(0, str(root / 'third_party/raco_aliked_lightglue/RaCo'))
    try:
        from loma import LoMa, LoMaR
        from loma.loma import filter_matches
        from raco import RaCo
    except ImportError as exc:
        raise ImportError(f'RaCo / LoMa-R dependencies are missing. See README.md ({exc})') from exc

    if mono_config is None:
        detector = RaCo(weights=str(raco_weights), max_num_keypoints=16384,
                        sort_by_ranker=True)
        cfg = LoMaR(weights_url=None, compile=False)
    else:
        class NativeRaCo(SparseSampling, RaCo):
            pass

        detector = NativeRaCo(weights=str(raco_weights),
                              max_num_keypoints=mono_config['max_candidates'],
                              nms_radius=mono_config['nms_radius'],
                              subpixel_sampling=mono_config['subpixel_sampling'],
                              ranker=True, sort_by_ranker=False)
        cfg = LoMaR(weights_url=None, compile=False,
                    filter_threshold=mono_config['filter_threshold'])
    detector = detector.eval().to(device)
    matcher = LoMa(cfg).eval().to(device)
    state = torch.load(matcher_weights, map_location='cpu', weights_only=True)
    missing, unexpected = matcher.load_state_dict(state, strict=False)
    unexpected = [key for key in unexpected
                  if not matcher._is_unexpected_extra_layer_key(key, matcher.cfg.n_layers)]
    if missing or unexpected:
        raise ValueError(f'LoMa weight mismatch: missing={missing}, unexpected={unexpected}')
    print(f'Loaded LoMa-R with bundled {matcher.cfg.input_dim}D '
          f'DeDoDe-{matcher.cfg.descriptor[-1].upper()} descriptor: {matcher_weights}')
    return detector, matcher._descriptor, matcher, filter_matches


def describe_loma_r_keypoints(descriptor, image, keypoints):
    """Pad only the ViT input. Top-left pixel coordinates stay unchanged."""
    height, width = image.shape[-2:]
    if width % 14 or height % 14:
        image = F.pad(image, (0, -width % 14, 0, -height % 14), mode='replicate')
    normalized = 2 * keypoints / keypoints.new_tensor(image.shape[-2:][::-1]) - 1
    return descriptor.describe_keypoints(image[None], normalized)['descriptions']


def raco_features(detector, descriptor, image):
    """Rank RaCo candidates by grid cell, then describe the retained pixels."""
    raw = detector.extract(image)
    selected = select_grid_keypoints(raw['keypoints'][0].cpu().numpy(),
                                     raw['ranker_scores'][0].cpu().numpy(),
                                     image.shape[-2:][::-1])
    points = raw['keypoints'][:, selected]
    desc = describe_loma_r_keypoints(descriptor, image, points)
    return {'keypoints': points, 'descriptors': desc}


def loma_match_indices(matcher, filter_matches, kpts0, kpts1,
                       desc0, desc1, size0, size1, *, return_scores=False):
    """Match precomputed features using LoMa's normalized-coordinate API."""
    device = next(matcher.parameters()).device
    keypoints = []
    for xy, (width, height) in ((kpts0, size0), (kpts1, size1)):
        xy = torch.as_tensor(xy, dtype=torch.float32, device=device)
        keypoints.append(2 * xy[None] / xy.new_tensor([width, height]) - 1)
    descriptors = [torch.as_tensor(desc, dtype=torch.float32, device=device)[None]
                   for desc in (desc0, desc1)]
    with torch.inference_mode():
        scores = matcher(*keypoints, *descriptors)['scores']
        matches0, _, confidence, _ = filter_matches(scores, matcher.cfg.filter_threshold)
    indices = torch.where(matches0[0] >= 0)[0]
    pairs = torch.stack((indices, matches0[0, indices]), dim=-1).cpu().numpy()
    if return_scores:
        return pairs, confidence[0, indices].float().cpu().numpy()
    return pairs


def read_fixed_pairs(path, img_names):
    indices = {name: i for i, name in enumerate(img_names)}
    pairs = []
    seen = set()
    degree = [0] * len(img_names)
    with open(path) as stream:
        for line in stream:
            names = line.split()
            if not names:
                continue
            if len(names) != 2 or names[0] not in indices or names[1] not in indices:
                raise ValueError(f'Invalid pair in {path}: {line.strip()}')
            pair = (indices[names[0]], indices[names[1]])
            undirected = tuple(sorted(pair))
            if pair[0] == pair[1] or undirected in seen:
                raise ValueError(f'Duplicate or self pair in {path}: {line.strip()}')
            seen.add(undirected)
            for i in pair:
                degree[i] += 1
                if degree[i] > MAX_PAIRS_PER_IMAGE:
                    raise ValueError(f'{img_names[i]} exceeds {MAX_PAIRS_PER_IMAGE} pairs in {path}')
            pairs.append(pair)
    if not pairs:
        raise ValueError(f'Empty pair list: {path}')
    print(f'Fixed pairs: {len(pairs)} from {path}')
    return pairs


def save_candidate_pairs(out_dir, img_names, pairs):
    """Record proposals before either matching or verification can drop them."""
    path = Path(out_dir) / 'candidate_pairs.txt'
    with path.open('w') as stream:
        for i, j in pairs:
            stream.write(f'{img_names[i]} {img_names[j]}\n')


# ── 3D helpers ────────────────────────────────────────────────────────────────

def unproject(uv, d, K, R, t):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (uv[0] - cx) / fx * d
    y = (uv[1] - cy) / fy * d
    return R.T @ (np.array([x, y, d]) - t)


def image_sizes(img_names, img_dir):
    from PIL import Image
    with_sizes = []
    for name in img_names:
        with Image.open(str(Path(img_dir) / name)) as image:
            if image.getexif().get(0x0112, 1) not in (1, None):
                raise ValueError(f'EXIF orientation needs explicit pixel transform: {name}')
            with_sizes.append(image.size)
    return with_sizes


def require_simple_preprocessing(sizes):
    """Reject crops/padding until their pixel transforms are propagated to K."""
    if len(set(sizes)) != 1:
        raise ValueError('Mixed image sizes require crop/padding-aware camera transforms')
    if any(not 0.5 <= height / width <= 2.0 for width, height in sizes):
        raise ValueError('Extreme aspect ratios are center-cropped by the image preprocessor')


def group_intrinsics_at_resolution(group_ids, group_cams, sizes, width, height):
    result = np.repeat(np.eye(3, dtype=np.float64)[None], len(group_ids), axis=0)
    for i, (gid, (iw, ih)) in enumerate(zip(group_ids, sizes)):
        fx, fy, cx, cy = group_cams[gid]
        result[i, 0, (0, 2)] = (fx * width / iw, cx * width / iw)
        result[i, 1, (1, 2)] = (fy * height / ih, cy * height / ih)
    return result


def normalized_pair(ci, cj, matches):
    """COLMAP pair IDs always store the lower image ID first."""
    if ci == cj:
        raise ValueError('Self pair has no two-view geometry')
    return (ci, cj, matches) if ci < cj else (cj, ci, matches[:, ::-1].copy())


def select_grid_keypoints(keypoints, ranker_scores, image_size,
                          cells_short_side=32, max_keypoints=8192):
    """Round-robin ranked candidates across square cells in the image frame."""
    keypoints = np.asarray(keypoints)
    scores = np.asarray(ranker_scores)
    width, height = image_size
    if (keypoints.ndim != 2 or keypoints.shape[1] != 2 or
            scores.shape != (len(keypoints),)):
        raise ValueError('Expected aligned (N, 2) keypoints and (N,) ranker scores')
    if width <= 0 or height <= 0 or cells_short_side <= 0 or max_keypoints <= 0:
        raise ValueError('Image size, grid size and keypoint limit must be positive')
    valid = (np.isfinite(keypoints).all(axis=1) & np.isfinite(scores) &
             (keypoints[:, 0] >= 0) & (keypoints[:, 0] < width) &
             (keypoints[:, 1] >= 0) & (keypoints[:, 1] < height))
    indices = np.flatnonzero(valid)
    if not len(indices):
        return indices
    cell_size = min(width, height) / cells_short_side
    cols = int(np.ceil(width / cell_size))
    xy = np.floor(keypoints[indices] / cell_size).astype(np.int64)
    cell_id = xy[:, 1] * cols + xy[:, 0]
    # Stable tie-breaking makes repeated extraction deterministic.
    ranked = np.argsort(-scores[indices], kind='stable')
    ordered = ranked[np.argsort(cell_id[ranked], kind='stable')]
    ordered_cells = cell_id[ordered]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered_cells)) + 1]
    lengths = np.diff(np.r_[starts, len(ordered)])
    # Group the first, second, ... ranked point from every occupied cell.
    positions = np.arange(len(ordered)) - np.repeat(starts, lengths)
    order = np.lexsort((ordered_cells, positions))[:max_keypoints]
    return indices[ordered[order]]


def verify_ground_air_matches(raw_ga, keypoints, group_ids, group_cams,
                              sizes, Wsp, Hsp, max_error=5.0, min_inliers=20):
    """Calibrated two-view verification in original-image pixel coordinates."""
    cameras = {}
    for i, (gid, (width, height)) in enumerate(zip(group_ids, sizes)):
        if gid not in cameras:
            if len(group_cams[gid]) != 4:
                raise ValueError('GA E-RANSAC requires PINHOLE group intrinsics')
            cameras[gid] = pycolmap.Camera(
                model='PINHOLE', width=width, height=height,
                params=list(group_cams[gid]))
    options = pycolmap.RANSACOptions(max_error=max_error, min_inlier_ratio=0.05,
                                    max_num_trials=20000, random_seed=42)
    verified = {}
    total = retained = 0
    for (ci, cj), pair in tqdm(raw_ga.items(), desc='GA E-RANSAC'):
        total += len(pair)
        if len(pair) < min_inliers:
            continue
        first = np.asarray(keypoints[ci][pair[:, 0], :2], dtype=np.float64).copy()
        second = np.asarray(keypoints[cj][pair[:, 1], :2], dtype=np.float64).copy()
        first *= (sizes[ci][0] / Wsp, sizes[ci][1] / Hsp)
        second *= (sizes[cj][0] / Wsp, sizes[cj][1] / Hsp)
        result = pycolmap.estimate_essential_matrix(
            first, second, cameras[group_ids[ci]], cameras[group_ids[cj]], options)
        if result is None or result['num_inliers'] < min_inliers:
            continue
        mask = np.asarray(result['inlier_mask'], dtype=bool)
        if mask.shape != (len(pair),):
            raise ValueError(f'Invalid E-RANSAC mask for pair {(ci, cj)}')
        verified[(ci, cj)] = pair[mask]
        retained += int(mask.sum())
    print(f'GA E-RANSAC: {len(raw_ga):,} pairs / {total:,} raw matches -> '
          f'{len(verified):,} pairs / {retained:,} inliers '
          f'(threshold {max_error:g}px, minimum {min_inliers})')
    return verified


# ── Database export ──────────────────────────────────────────────────────────

def export_db(db_path, sp_kp, raw_match_data, cameras_in,
              Wd, Hd, N, img_names, img_dir, group_ids, group_cams,
              prior_focal_length=False):
    from utils.database import COLMAPDatabase
    db_p = Path(db_path)
    if db_p.exists(): db_p.unlink()
    db = COLMAPDatabase.connect(db_p)
    db.create_tables()
    sizes = image_sizes(img_names, img_dir)
    model_id = 1  # PINHOLE: fx, fy, cx, cy
    for gid, (fx, fy, cx, cy) in group_cams.items():
        members = [sizes[i] for i, group in enumerate(group_ids) if group == gid]
        if len(set(members)) != 1:
            raise ValueError(f'Camera group {gid} mixes image sizes: {set(members)}')
        width, height = members[0]
        db.add_camera(model_id, width, height, np.array([fx, fy, cx, cy]),
                      prior_focal_length=prior_focal_length, camera_id=gid)
    for i, name in enumerate(img_names):
        db.execute("INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (i + 1, name, group_ids[i], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    for cam in range(N):
        kp = sp_kp[cam].copy()
        kp[:, 0] *= sizes[cam][0] / Wd
        kp[:, 1] *= sizes[cam][1] / Hd
        db.execute("INSERT INTO keypoints VALUES (?,?,?,?)",
                   (cam + 1, len(kp), 2, kp.astype(np.float32).tobytes()))
    MAX_IMG_ID = 2147483647
    for (ci, cj), pr in raw_match_data.items():
        ci, cj, pr = normalized_pair(ci, cj, pr)
        db.execute("INSERT INTO matches VALUES (?,?,?,?)",
                   (int((ci + 1) * MAX_IMG_ID + (cj + 1)), len(pr), 2, pr.astype(np.uint32).tobytes()))
    db.commit(); db.close()
    pairs_path = db_p.with_suffix('.pairs.txt')
    with open(pairs_path, 'w') as f:
        for ci, cj in raw_match_data.keys():
            f.write(f'{img_names[min(ci, cj)]} {img_names[max(ci, cj)]}\n')
    with pycolmap.ostream():
        pycolmap.verify_matches(str(db_p.absolute()), str(pairs_path.absolute()),
                                 options=dict(ransac=dict(max_num_trials=20000, min_inlier_ratio=0.1)))


# ── Camera grouping (EXIF) ───────────────────────────────────────────────────

def group_cameras_by_exif(img_names, img_dir, K_all, Wd, Hd, cam0):
    from PIL import Image
    sizes = image_sizes(img_names, img_dir)
    groups = {}; gids = []
    for name, size in zip(img_names, sizes):
        with Image.open(img_dir / name) as image:
            exif = image.getexif()
        key = (exif.get(271, '?'), exif.get(272, '?'), size)
        if key not in groups: groups[key] = len(groups) + 1
        gids.append(groups[key])
    group_cams = {}
    for gid in set(gids):
        idxs = [i for i in range(len(gids)) if gids[i] == gid]
        width, height = sizes[idxs[0]]
        fx = np.median(K_all[idxs, 0, 0]) * (width / Wd)
        fy = np.median(K_all[idxs, 1, 1]) * (height / Hd)
        cx = np.median(K_all[idxs, 0, 2]) * (width / Wd)
        cy = np.median(K_all[idxs, 1, 2]) * (height / Hd)
        group_cams[gid] = (fx, fy, cx, cy)
        gname = list(groups.keys())[list(groups.values()).index(gid)]
        print(f"  Camera {gid} ({gname}): fx={fx:.1f} fy={fy:.1f}  ({len(idxs)} images)")
    return gids, group_cams


def intrinsics_from_colmap_model(model_dir, img_names, group_ids, sizes):
    """Map a calibrated COLMAP PINHOLE model onto the current image groups."""
    cameras, images, _ = colmap_utils.read_model(str(model_dir), ext='.bin')
    by_name = {image.name: image for image in images.values()}
    if not all(name in by_name for name in img_names):
        missing = [name for name in img_names if name not in by_name]
        raise ValueError(f'Intrinsics model lacks {len(missing)} images: {missing[:3]}')
    group_cams = {}
    for name, group_id, size in zip(img_names, group_ids, sizes):
        image = by_name[name]
        camera = cameras[image.camera_id]
        if camera.model != 'PINHOLE' or (camera.width, camera.height) != size:
            raise ValueError(f'Incompatible camera for {name}: {camera.model} '
                             f'{camera.width}x{camera.height}, image {size}')
        params = tuple(map(float, camera.params))
        if group_id in group_cams and not np.allclose(group_cams[group_id], params,
                                                       rtol=0, atol=1e-6):
            raise ValueError(f'Image group {group_id} has inconsistent intrinsics')
        group_cams[group_id] = params
    return group_cams


# ── 3D init (depth weighted avg) ─────────────────────────────────────────────

def init_3d_points(tracks, K_sp, ext_all, depth_sp, conf_sp, Wsp, Hsp):
    track_data = {}
    for tid, (root, obs_list) in enumerate(tqdm(tracks.items(), desc="3D init")):
        M = len(obs_list)
        cams = np.array([cam for cam, _ in obs_list])
        uvs = np.array([uv for _, uv in obs_list])
        uv_int = np.round(uvs).astype(int)
        uv_int[:, 0] = uv_int[:, 0].clip(0, Wsp - 1)
        uv_int[:, 1] = uv_int[:, 1].clip(0, Hsp - 1)
        c_vals = conf_sp[cams, uv_int[:, 1], uv_int[:, 0]]
        d_vals = depth_sp[cams, uv_int[:, 1], uv_int[:, 0]]
        valid = d_vals > 0
        if valid.sum() < 2: continue
        X_sum = np.zeros(3); C_sum = 0.0
        for idx in range(M):
            if not valid[idx]: continue
            Ki = K_sp[cams[idx]]; Ri = ext_all[cams[idx], :3, :3]; ti = ext_all[cams[idx], :3, 3]
            X_sum += c_vals[idx] * unproject(uvs[idx], d_vals[idx], Ki, Ri, ti)
            C_sum += c_vals[idx]
        if C_sum > 0:
            track_data[tid] = {'X': X_sum / C_sum, 'obs': [(cam, uv) for idx, (cam, uv) in enumerate(obs_list) if valid[idx]]}
    # Front-check
    ok_tracks = {}
    for tid, td in track_data.items():
        Xw = td['X']; ok = True
        for cam, _ in td['obs']:
            if (ext_all[cam, :3, :3] @ Xw + ext_all[cam, :3, 3])[2] <= 0.01:
                ok = False; break
        if ok: ok_tracks[tid] = td
    print(f"Tracks after front-check: {len(ok_tracks)}")
    return ok_tracks


# ── Camera-disjoint Union-Find ───────────────────────────────────────────────

def camera_disjoint_uf(obs_pairs, kp_store):
    parent = {}; root_cams = {}
    def find(x):
        parent.setdefault(x, x); root_cams.setdefault(x, {kp_store[x][0]})
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb: return True
        cams_a = root_cams.setdefault(ra, set()); cams_b = root_cams.setdefault(rb, set())
        if cams_a & cams_b: return False
        parent[rb] = ra; cams_a |= cams_b; del root_cams[rb]
        return True
    merged = rejected = 0
    for ki, kj, _, _ in obs_pairs:
        if union(ki, kj): merged += 1
        else: rejected += 1
    print(f"UF: merged={merged:,} rejected={rejected:,} ({100 * merged / max(1, merged + rejected):.1f}% accepted)")
    all_nodes = set()
    for ki, kj, _, _ in obs_pairs: all_nodes.add(ki); all_nodes.add(kj)
    tracks = defaultdict(list)
    for kid in all_nodes:
        root = find(kid)
        cam, uv = kp_store[kid]
        tracks[root].append((cam, uv))
    return tracks, find


# ── Angular filter ───────────────────────────────────────────────────────────

def angular_filter(pair_obs, kp_store, K_sp, ext_all, depth_sp, Wsp, Hsp,
                   is_ground, tau_aa, tau_ga):
    obs_pairs = []
    stats = {'aa_total': 0, 'aa_pass': 0, 'gg_total': 0, 'gg_pass': 0,
             'ga_total': 0, 'ga_pass': 0}
    K_inv = np.linalg.inv(K_sp)
    for (ci, cj), items in tqdm(pair_obs.items(), desc="Angular"):
        ki_list, kj_list = zip(*items)
        n = len(ki_list)
        uvi = np.array([kp_store[ki][1] for ki in ki_list])
        uvj = np.array([kp_store[kj][1] for kj in kj_list])
        ui, vi = np.round(uvi[:, 0]).astype(int), np.round(uvi[:, 1]).astype(int)
        uj, vj = np.round(uvj[:, 0]).astype(int), np.round(uvj[:, 1]).astype(int)
        valid = (ui >= 0) & (ui < Wsp) & (vi >= 0) & (vi < Hsp) & (uj >= 0) & (uj < Wsp) & (vj >= 0) & (vj < Hsp)
        if valid.any():
            di = depth_sp[ci, vi.clip(0, Hsp - 1), ui.clip(0, Wsp - 1)]
            dj = depth_sp[cj, vj.clip(0, Hsp - 1), uj.clip(0, Wsp - 1)]
            valid &= (di > 0) & (dj > 0)
        if not valid.any(): continue

        is_ga = (is_ground[ci] != is_ground[cj])
        tau = tau_ga if is_ga else tau_aa
        Ri, Rj = ext_all[ci, :3, :3], ext_all[cj, :3, :3]
        ti, tj = ext_all[ci, :3, 3], ext_all[cj, :3, 3]
        cam_i, cam_j = -Ri.T @ ti, -Rj.T @ tj
        uv_hi = np.stack([uvi[:, 0] * di, uvi[:, 1] * di, di], axis=1)
        Xi = np.einsum('ij,nj->ni', Ri.T, (np.einsum('ij,nj->ni', K_inv[ci], uv_hi) - ti))
        r_proj = Xi - cam_j; r_proj /= np.linalg.norm(r_proj, axis=1, keepdims=True)
        uv_obs = np.stack([uvj[:, 0], uvj[:, 1], np.ones(n)], axis=1)
        r_obs = np.einsum('ij,nj->ni', Rj.T, np.einsum('ij,nj->ni', K_inv[cj], uv_obs))
        r_obs /= np.linalg.norm(r_obs, axis=1, keepdims=True)
        err_fwd = np.arccos(np.clip(np.sum(r_proj * r_obs, axis=1), -1, 1)) * 180 / np.pi
        uv_hj = np.stack([uvj[:, 0] * dj, uvj[:, 1] * dj, dj], axis=1)
        Xj = np.einsum('ij,nj->ni', Rj.T, (np.einsum('ij,nj->ni', K_inv[cj], uv_hj) - tj))
        r_proj2 = Xj - cam_i; r_proj2 /= np.linalg.norm(r_proj2, axis=1, keepdims=True)
        uv_obs2 = np.stack([uvi[:, 0], uvi[:, 1], np.ones(n)], axis=1)
        r_obs2 = np.einsum('ij,nj->ni', Ri.T, np.einsum('ij,nj->ni', K_inv[ci], uv_obs2))
        r_obs2 /= np.linalg.norm(r_obs2, axis=1, keepdims=True)
        err_bwd = np.arccos(np.clip(np.sum(r_proj2 * r_obs2, axis=1), -1, 1)) * 180 / np.pi
        inlier = valid & (np.maximum(err_fwd, err_bwd) <= tau)
        if is_ga:
            stats['ga_total'] += n; stats['ga_pass'] += inlier.sum()
        elif is_ground[ci]:  # both ground
            stats['gg_total'] += n; stats['gg_pass'] += inlier.sum()
        else:  # both air
            stats['aa_total'] += n; stats['aa_pass'] += inlier.sum()
        for k in np.where(inlier)[0]:
            obs_pairs.append((ki_list[k], kj_list[k], ci, cj))
    print(f"  AA (τ={tau_aa}°): {stats['aa_total']:,} → {stats['aa_pass']:,} "
          f"({100 * stats['aa_pass'] / max(1, stats['aa_total']):.1f}%)")
    print(f"  GG (τ={tau_aa}°): {stats['gg_total']:,} → {stats['gg_pass']:,} "
          f"({100 * stats['gg_pass'] / max(1, stats['gg_total']):.1f}%)")
    print(f"  Air-Ground (τ={tau_ga}°): {stats['ga_total']:,} → {stats['ga_pass']:,} "
          f"({100 * stats['ga_pass'] / max(1, stats['ga_total']):.1f}%)")
    return obs_pairs


# ── Top-K filter ─────────────────────────────────────────────────────────────

def topk_filter(obs_pairs, tracks, kp_store, conf_sp, Wsp, Hsp, topk, find_fn):
    if topk <= 0:
        return [(ki, kj) for ki, kj, _, _ in obs_pairs]
    track_len = {}
    for kid in kp_store:
        root = find_fn(kid)
        track_len[kid] = len(tracks.get(root, []))
    groups = defaultdict(list)
    conf_cache = {}
    for idx, (ki, kj, ci, cj) in enumerate(obs_pairs):
        tl = max(track_len.get(ki, 0), track_len.get(kj, 0))
        for kid in (ki, kj):
            if kid not in conf_cache:
                cam, uv = kp_store[kid]
                uvi = np.round(uv).astype(int)
                uvi[0] = np.clip(uvi[0], 0, Wsp - 1); uvi[1] = np.clip(uvi[1], 0, Hsp - 1)
                conf_cache[kid] = conf_sp[cam, uvi[1], uvi[0]]
        avg = (conf_cache[ki] + conf_cache[kj]) / 2
        groups[(ci, cj)].append((idx, (tl, avg)))
    filtered = []
    for items in groups.values():
        items.sort(key=lambda x: x[1], reverse=True)
        for idx, _ in items[:topk]:
            ki, kj, _, _ = obs_pairs[idx]; filtered.append((ki, kj))
    return filtered


# ── Build COLMAP model ───────────────────────────────────────────────────────

def build_colmap_model(track_data, group_ids, group_cams, ext_all, img_names,
                       K_all, Wd, Hd, Wsp, Hsp, cameras_in, img_dir=None):
    cam0 = list(cameras_in.values())[0]
    sizes = image_sizes(img_names, img_dir) if img_dir is not None else [(cam0.width, cam0.height)] * len(img_names)
    cams_out = {}
    for gid, (fx, fy, cx, cy) in group_cams.items():
        members = {sizes[i] for i, group in enumerate(group_ids) if group == gid}
        if len(members) != 1:
            raise ValueError(f'Camera group {gid} mixes image sizes: {members}')
        width, height = members.pop()
        cams_out[gid] = colmap_utils.Camera(id=gid, model='PINHOLE',
                                             width=width, height=height,
                                             params=np.array([fx, fy, cx, cy], dtype=np.float64))
    img_xys = defaultdict(list); img_p3d = defaultdict(list)
    pt_imgs = defaultdict(list); pt_p2ds = defaultdict(list)
    for pt_id, (tid, td) in enumerate(track_data.items()):
        pid = pt_id + 1
        for cam, uv in td['obs']:
            iid = int(cam) + 1; p2d = len(img_xys[iid])
            img_xys[iid].append(uv.astype(np.float64)); img_p3d[iid].append(pid)
            pt_imgs[pid].append(iid); pt_p2ds[pid].append(p2d)
    imgs_out = {}
    for iid in range(1, len(img_names) + 1):
        xys = np.array(img_xys[iid], dtype=np.float64) if img_xys[iid] else np.zeros((0, 2))
        if len(xys) > 0:
            xys[:, 0] *= sizes[iid - 1][0] / Wsp
            xys[:, 1] *= sizes[iid - 1][1] / Hsp
        p3d = np.array(img_p3d[iid], dtype=np.int64) if img_p3d[iid] else np.zeros(0, dtype=np.int64)
        i = iid - 1; Ri, ti = ext_all[i, :3, :3], ext_all[i, :3, 3]
        imgs_out[iid] = colmap_utils.Image(
            id=iid, qvec=colmap_utils.rotmat2qvec(Ri.astype(np.float64)),
            tvec=ti.astype(np.float64), camera_id=group_ids[i],
            name=img_names[i], xys=xys, point3D_ids=p3d)
    pts_out = {}
    for pt_id, (tid, td) in enumerate(track_data.items()):
        pid = pt_id + 1
        pts_out[pid] = colmap_utils.Point3D(
            id=pid, xyz=td['X'].astype(np.float64),
            rgb=np.array([128, 128, 128], dtype=np.uint8), error=np.float64(0.0),
            image_ids=np.array(pt_imgs.get(pid, []), dtype=np.int32),
            point2D_idxs=np.array(pt_p2ds.get(pid, []), dtype=np.int32))
    return cams_out, imgs_out, pts_out


# ── Evaluate ─────────────────────────────────────────────────────────────────

def evaluate_ate(out_dir, ext_all, img_names, scene):
    if not (Path(scene)/'sparse/1/images.bin').is_file():
        print('No reference poses, skipping evaluation')
        return
    _, gt_imgs, _ = colmap_utils.read_model(f'{scene}/sparse/1', ext='.bin')
    gt = {img.name: (colmap_utils.qvec2rotmat(img.qvec), np.asarray(img.tvec)) for img in gt_imgs.values()}
    vggt = {img_names[i]: (ext_all[i, :3, :3], ext_all[i, :3, 3]) for i in range(len(img_names))}
    _, ba_imgs, _ = colmap_utils.read_model(out_dir, ext='.bin')
    pred = {img.name: (colmap_utils.qvec2rotmat(img.qvec), np.asarray(img.tvec)) for img in ba_imgs.values()}

    def cc(R, t): return -(R.T @ t)
    from utils.metrics import similarity as umeyama
    common = sorted(set(gt) & set(vggt) & set(pred))
    if len(common) < 3:
        print("Insufficient common views for evaluation")
        return
    cg = np.array([cc(*gt[n]) for n in common])
    cv = np.array([cc(*vggt[n]) for n in common])
    cp = np.array([cc(*pred[n]) for n in common])
    def aligned_ate(centers):
        scale, rotation, shift = umeyama(centers, cg)
        residual = scale * centers @ rotation.T + shift - cg
        return np.sqrt(np.mean(np.sum(residual**2, axis=1)))

    try:
        ate_v, ate_b = aligned_ate(cv), aligned_ate(cp)
    except (ValueError, np.linalg.LinAlgError) as exc:
        print(f"Skipping ATE evaluation because alignment failed ({exc})")
        return
    print(f"\n=== Results ===\nVGGT ATE = {ate_v:.4f}\nBA ATE   = {ate_b:.4f}")
    print(f"Evaluated images: {len(common)}")
    return ate_b


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="VGGT-BA: Bundle Adjustment with VGGT predictions")
    parser.add_argument("--scene", default="input/lib")
    parser.add_argument("--output", default=None,
                        help="Output model directory; defaults to output/<scene>/sparse/0")
    parser.add_argument("--intrinsics_model", default=None,
                        help="COLMAP PINHOLE model supplying fixed K by image name; default VGGT group median")
    parser.add_argument("--sp_res", type=int, default=1600,
                        help="Maximum feature image long edge in pixels (downscale only)")
    parser.add_argument("--features", choices=["superpoint", "raco-dedode-loma-r"], default="superpoint")
    parser.add_argument("--pairs_file", default=None, help="Fixed image pair list (one pair of names per line)")
    parser.add_argument("--merge_radius", type=float, default=None,
                        help="Keypoint merge radius in matching-resolution pixels")
    parser.add_argument("--tau_aa", type=float, default=1.0, help="Angular filter for same-type pairs (°)")
    parser.add_argument("--tau_ga", type=float, default=1.0, help="Angular filter for air-ground pairs (°)")
    parser.add_argument('--ga_geometry', choices=('essential', 'none'), default='none',
                        help='Optional E-RANSAC before angular filtering for air-ground pairs')
    parser.add_argument('--ga_max_error', type=float, default=5.0,
                        help='E-RANSAC maximum reprojection error in original-image pixels')
    parser.add_argument('--ga_min_inliers', type=int, default=20,
                        help='Minimum E-RANSAC inliers required to keep an air-ground pair')
    parser.add_argument("--topk", type=int, default=500,
                        help="Max observations per image pair; <=0 keeps all")
    parser.add_argument("--max_iter", type=int, default=150)
    parser.add_argument("--skip_point_coloring", action="store_true",
                        help="Skip original-image RGB sampling for faster model export")
    parser.add_argument('--legacy_visual_ra', action='store_true',
                        help='Use RA on the frozen raw cache before the legacy angular gate')
    from utils.global_v2.pipeline import options, resolve_profile
    options(parser)
    args = resolve_profile(parser, parser.parse_args(argv))
    if args.sp_res <= 0 or args.memory_mb <= 0:
        parser.error('Feature limit and memory budget must be positive')
    if args.pipeline == 'global_v2':
        if args.legacy_visual_ra:
            parser.error('--legacy_visual_ra is only for the legacy comparison')
        if (args.resume and args.match_cache) or (args.resume_after and not args.resume):
            parser.error('Use --resume with --resume_after, or --match_cache independently')
        return args
    if (args.resume or args.report_only or args.dense or args.no_gp or args.no_completion
            or args.no_ra or args.direct_ba or args.no_refine or args.stop_after != 'export'):
        parser.error('Stage controls require --pipeline global_v2')
    if args.legacy_visual_ra and not args.match_cache:
        parser.error('--legacy_visual_ra requires --match_cache')
    if args.merge_radius is not None and args.merge_radius <= 0:
        parser.error('--merge_radius must be positive')
    if args.ga_max_error <= 0 or args.ga_min_inliers < 5:
        parser.error('--ga_max_error must be positive and --ga_min_inliers at least 5')
    if args.features == 'raco-dedode-loma-r' and not args.output:
        parser.error('--features raco-dedode-loma-r requires a separate --output directory')
    return args


def main():
    args = parse_args()
    if args.pipeline == "global_v2":
        from utils.global_v2.pipeline import run
        return run(args)
    from utils.global_v2.pipeline import publish
    from utils.global_v2.model import read_checked
    dest = Path(args.output or f'output/{Path(args.scene).name}/sparse/0')
    with publish(dest) as tmp_out:
        args.output = str(tmp_out)
        legacy(args)
        read_checked(tmp_out)
    print("Published",dest)


def legacy(args):
    try: sys.stdout.reconfigure(line_buffering=True)
    except: pass
    device = "cuda" if torch.cuda.is_available() else "cpu"
    np.random.seed(42)

    scene = args.scene

    # 1. Load data ─────────────────────────────────────────────────────────────
    npz_path = Path(scene) / 'predictions.npz'
    if not npz_path.is_file():
        npz_path = next(Path(scene).glob('*.npz'))
    d = np.load(str(npz_path))
    depth_all = d['depth'][0, ..., 0]; conf_all = d['depth_conf'][0]
    ext_all = d['extrinsics'][0]; K_all = d['intrinsics'][0]
    img_names = [str(n) for n in d['image_names']]
    N, Hd, Wd = depth_all.shape
    is_ground = [n.startswith('Terr_') for n in img_names]
    print(f"Loaded: {N} images ({Hd}x{Wd})")

    cameras_in, _, _ = colmap_utils.read_model(f'{scene}/sparse/0', ext='.bin')
    img_dir = Path(scene) / 'images'

    # EXIF camera groups
    cam0 = list(cameras_in.values())[0]
    group_ids, group_cams = group_cameras_by_exif(img_names, img_dir, K_all, Wd, Hd, cam0)
    sizes = image_sizes(img_names, img_dir)
    if args.intrinsics_model:
        group_cams = intrinsics_from_colmap_model(args.intrinsics_model,
                                                  img_names, group_ids, sizes)
        print(f"Using fixed intrinsics from {args.intrinsics_model}: {group_cams}")
    require_simple_preprocessing(sizes)
    K_all = group_intrinsics_at_resolution(group_ids, group_cams, sizes, Wd, Hd)

    out_dir = args.output

    # 2. Image loading ───────────────────────────────────────────────────────────────
    image_paths = [str(img_dir / name) for name in img_names]
    use_loma = args.features == 'raco-dedode-loma-r'
    if args.match_cache:
        from utils.global_v2 import matching, rotation
        from utils.global_v2.scene import Scene, transform
        cached = Scene(args)
        if cached.rig or np.any(cached.radial) or not np.allclose(cached.Kd, K_all):
            raise ValueError("Legacy comparison requires the same PINHOLE intrinsics")
        sources = matching.proposals(cached,args)
        frozen,_ = matching.raw_cache(cached,args,sources,Path(out_dir))
        Wsp,Hsp = map(int,cached.features[0])
        sp_kp = [transform(A,p) for A,p in zip(cached.Af,cached.kp)]
        if args.legacy_visual_ra:
            _,measurements,_ = rotation.verify(cached,cached.R,cached.C,frozen)
            R,C,stats = rotation.average(cached,cached.R,cached.C,measurements)
            ext_all = np.concatenate([R,-R@C[...,None]],axis=2)
            from utils.global_v2.report import dump
            dump(Path(out_dir)/'legacy_visual_ra.json',stats)
    else:
        imgs_tensor = load_feature_images(image_paths, args.sp_res)
        _, _, Hsp, Wsp = imgs_tensor.shape
        print(f"Feature grid: {Wsp}x{Hsp}, long-edge cap {args.sp_res}")
        imgs_sp = [imgs_tensor[i].float() if use_loma
                   else imgs_tensor[i].mean(dim=0, keepdim=True).unsqueeze(0).float()
                   for i in range(N)]
        del imgs_tensor

    depth_t = torch.tensor(depth_all[:, None, :, :], dtype=torch.float32)
    depth_sp = F.interpolate(depth_t, size=(Hsp, Wsp), mode='bilinear', align_corners=False).squeeze(1).numpy()
    conf_t = torch.tensor(conf_all[:, None, :, :], dtype=torch.float32)
    conf_sp = F.interpolate(conf_t, size=(Hsp, Wsp), mode='bilinear', align_corners=False).squeeze(1).numpy()
    del depth_t, conf_t
    K_sp = group_intrinsics_at_resolution(group_ids, group_cams, sizes, Wsp, Hsp)

    if not args.match_cache:
        # 3. Feature extraction ────────────────────────────────────────────────────────
        if use_loma:
            sp, descriptor, lg, loma_filter = load_raco_dedode_loma_frontend(device)
        else:
            from lightglue.superpoint import SuperPoint as HLOC_SP
            from lightglue.models.matchers.lightglue import LightGlue as HLOC_LG
            ckpt = Path(__file__).resolve().parent / 'weights/sp_lg_100h.ckpt'
            sp = HLOC_SP({'max_num_keypoints': 8192, 'force_num_keypoints': False,
                          'detection_threshold': 0.005, 'nms_radius': 3, 'trainable': False}).eval().to(device)
            sd = torch.load(ckpt, map_location='cpu', weights_only=False)
            if 'state_dict' in sd: sd = sd['state_dict']
            for k in list(sd.keys()):
                if k.startswith('model.'): del sd[k]
                elif k.startswith('superpoint.'): sd[k.replace('superpoint.', '', 1)] = sd.pop(k)
            sp.load_state_dict(sd, strict=False)
            lg = HLOC_LG({'filter_threshold': 0.1, 'flash': True, 'checkpointed': True}).eval().to(device)
            sd = torch.load(ckpt, map_location='cpu', weights_only=False)
            if 'state_dict' in sd: sd = sd['state_dict']
            for k in list(sd.keys()):
                if k.startswith('superpoint.'): del sd[k]
                elif k.startswith('model.'): sd[k.replace('model.', '', 1)] = sd.pop(k)
            lg.load_state_dict(sd, strict=False)

        sp_kp = [None] * N; sp_desc = [None] * N
        for i in tqdm(range(N), desc=args.features):
            with torch.no_grad():
                image = imgs_sp[i].to(device)
                if use_loma:
                    raw = raco_features(sp, descriptor, image)
                else:
                    raw = sp({"image": image})
            kp = raw['keypoints'][0].cpu().numpy(); valid = kp[:, 0] >= 0
            sp_kp[i] = kp[valid]
            desc = raw['descriptors'][0].cpu().numpy()
            sp_desc[i] = desc[valid] if use_loma else (
                desc[:, valid] if desc.shape[0] != len(valid) else desc[valid])
        del sp
        if use_loma:
            del descriptor

    # 4. Dedup ────────────────────────────────────────────────────────────────
    RADIUS = (args.merge_radius if args.merge_radius is not None else
              (1.5 * max(Wsp, Hsp) / 512 if use_loma else 1.5))
    print(f"Keypoint merge radius: {RADIUS:.3f} px at {max(Wsp, Hsp)} px long edge")
    kp_store = {}; cam_cell = {}; dedup_map = {}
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
                kid = len(kp_store); kp_store[kid] = (cam, uv)
                cam_cell[(cam, cx, cy)] = kid; found = kid
            dedup_map[(cam, ki)] = found

    if args.match_cache:
        pairs = list(frozen)
        save_candidate_pairs(out_dir, img_names, pairs)
        raw_match_data = {p:m[:,:2].astype(np.int32) for p,m in frozen.items() if len(m)}
    else:
        # 5. Pair matching ──────────────────────────────────────────────────────────
        pairs = (read_fixed_pairs(args.pairs_file, img_names) if args.pairs_file else
                 generate_pairs(img_names, ext_all, intrinsics=K_all,
                                depth=depth_all, depth_conf=conf_all))
        save_candidate_pairs(out_dir, img_names, pairs)
        raw_match_data = {}
        for ci, cj in tqdm(pairs, desc="Match"):
            if not len(sp_kp[ci]) or not len(sp_kp[cj]):
                continue
            if use_loma:
                pr = loma_match_indices(lg, loma_filter, sp_kp[ci], sp_kp[cj],
                                        sp_desc[ci], sp_desc[cj], (Wsp, Hsp), (Wsp, Hsp))
            else:
                with torch.no_grad():
                    sz0 = torch.tensor(imgs_sp[ci].shape[-2:][::-1], device=device).unsqueeze(0)
                    sz1 = torch.tensor(imgs_sp[cj].shape[-2:][::-1], device=device).unsqueeze(0)
                    out = lg({"image0": imgs_sp[ci].to(device),
                              "keypoints0": torch.from_numpy(sp_kp[ci]).unsqueeze(0).to(device),
                              "descriptors0": torch.from_numpy(sp_desc[ci]).unsqueeze(0).to(device),
                              "resize0": sz0,
                              "image1": imgs_sp[cj].to(device),
                              "keypoints1": torch.from_numpy(sp_kp[cj]).unsqueeze(0).to(device),
                              "descriptors1": torch.from_numpy(sp_desc[cj]).unsqueeze(0).to(device),
                              "resize1": sz1})
                m = out["matches"][0].cpu().numpy()
                if m.ndim == 2: pr = m
                else: pr = np.array([[j, m[j]] for j in range(len(m)) if m[j] > -1])
            if len(pr) > 0: raw_match_data[(ci, cj)] = pr
        del lg, sp_desc, imgs_sp

    raw_aa_gg = {}; raw_ga = {}
    for (ci, cj), pr in raw_match_data.items():
        if is_ground[ci] != is_ground[cj]: raw_ga[(ci, cj)] = pr
        else: raw_aa_gg[(ci, cj)] = pr

    db_path = os.path.join(out_dir, 'database.db')
    export_db(db_path, sp_kp, raw_aa_gg, cameras_in,
              Wsp, Hsp, N, img_names, str(img_dir), group_ids, group_cams,
              prior_focal_length=bool(args.intrinsics_model))
    metadata = dict(native_wh=sizes[0], feature_wh=[Wsp, Hsp], max_edge=args.sp_res,
                    merge_radius=RADIUS, frontend=args.features)
    (Path(out_dir) / 'features.json').write_text(json.dumps(metadata, indent=2) + '\n')

    # RANSAC inliers from AA/GG
    db_r = sqlite3.connect(db_path)
    ransac_matches = []; MAX_IMG_ID = 2147483647
    for pair_id, rows, cols, blob in db_r.execute('SELECT pair_id, rows, cols, data FROM two_view_geometries'):
        if blob is None or rows == 0: continue
        inliers = np.frombuffer(blob, dtype=np.uint32).reshape(rows, cols)
        ci = int((pair_id // MAX_IMG_ID) - 1); cj = int((pair_id % MAX_IMG_ID) - 1)
        if ci < 0 or cj < 0 or ci >= N or cj >= N: continue
        for k in range(len(inliers)):
            ki_r, kj_r = int(inliers[k, 0]), int(inliers[k, 1])
            if (ci, ki_r) in dedup_map and (cj, kj_r) in dedup_map:
                ransac_matches.append((dedup_map[(ci, ki_r)], dedup_map[(cj, kj_r)], ci, cj))
    db_r.close()

    ga_raw_total = sum(len(pair) for pair in raw_ga.values())
    # GA: verify cross-view matches before building tracks.
    if args.ga_geometry == 'essential':
        raw_ga = verify_ground_air_matches(raw_ga, sp_kp, group_ids, group_cams,
                                           sizes, Wsp, Hsp, args.ga_max_error,
                                           args.ga_min_inliers)
    ga_raw_count = 0
    for (ci, cj), pr in raw_ga.items():
        for k in range(len(pr)):
            ki_r, kj_r = int(pr[k, 0]), int(pr[k, 1])
            if (ci, ki_r) in dedup_map and (cj, kj_r) in dedup_map:
                ransac_matches.append((dedup_map[(ci, ki_r)], dedup_map[(cj, kj_r)], ci, cj))
                ga_raw_count += 1

    # Stats
    raw_aa = raw_gg = 0
    for (ci, cj), raw in raw_match_data.items():
        is_ga = (is_ground[ci] != is_ground[cj])
        if is_ga: continue
        elif is_ground[ci]: raw_gg += len(raw)
        else: raw_aa += len(raw)
    ran_aa = ran_gg = 0
    for _, _, ci, cj in ransac_matches:
        is_ga = (is_ground[ci] != is_ground[cj])
        if not is_ga:
            if is_ground[ci]: ran_gg += 1
            else: ran_aa += 1
    print(f"RANSAC inliers: {len(ransac_matches):,}")
    print(f"  AA: {raw_aa:,} → {ran_aa:,} ({100*ran_aa/max(1,raw_aa):.1f}%)")
    print(f"  GG: {raw_gg:,} → {ran_gg:,} ({100*ran_gg/max(1,raw_gg):.1f}%)")
    print(f"  Air-Ground: {ga_raw_total:,} raw matches -> {ga_raw_count:,} "
          f"({'E-RANSAC' if args.ga_geometry == 'essential' else 'project angular filter'})")

    # 7. Angular filter ───────────────────────────────────────────────────────
    pair_obs = defaultdict(list)
    for ki, kj, ci, cj in ransac_matches: pair_obs[(ci, cj)].append((ki, kj))
    obs_pairs = angular_filter(pair_obs, kp_store, K_sp, ext_all, depth_sp, Wsp, Hsp,
                               is_ground, args.tau_aa, args.tau_ga)
    if not obs_pairs:
        raise RuntimeError("No matches!")

    # 8. Camera-disjoint UF ───────────────────────────────────────────────────
    tracks, find_fn = camera_disjoint_uf(obs_pairs, kp_store)
    tracks = {k: v for k, v in tracks.items() if len(v) >= 2}
    print(f"Tracks (≥2): {len(tracks)}")

    # 9. Top-K filter ─────────────────────────────────────────────────────────
    obs_pairs = topk_filter(obs_pairs, tracks, kp_store, conf_sp, Wsp, Hsp, args.topk, find_fn)
    print(f"Top-K (K={args.topk}): {len(obs_pairs):,} obs")

    tracks, _ = camera_disjoint_uf([(ki, kj, 0, 0) for ki, kj in obs_pairs], kp_store)
    tracks = {k: v for k, v in tracks.items() if len(v) >= 3}
    print(f"Tracks (≥3): {len(tracks)}")

    # 10. 3D init ─────────────────────────────────────────────────────────────
    track_data = init_3d_points(tracks, K_sp, ext_all, depth_sp, conf_sp, Wsp, Hsp)
    if not track_data:
        raise RuntimeError("No valid tracks!")

    # 11. BA ───────────────────────────────────────────────────────────────────
    tmp = tempfile.mkdtemp(prefix='ba_')
    model_in = os.path.join(tmp, 'input'); os.makedirs(model_in)
    cams_out, imgs_out, pts_out = build_colmap_model(
        track_data, group_ids, group_cams, ext_all, img_names,
        K_all, Wd, Hd, Wsp, Hsp, cameras_in,
        img_dir=img_dir)
    colmap_utils.write_cameras_binary(cams_out, os.path.join(model_in, 'cameras.bin'))
    colmap_utils.write_images_binary(imgs_out, os.path.join(model_in, 'images.bin'))
    colmap_utils.write_points3D_binary(pts_out, os.path.join(model_in, 'points3D.bin'))

    recon = pycolmap.Reconstruction(); recon.read_binary(model_in)

    # Filter images with too few observations (likely outliers)
    n_before = recon.num_reg_images()
    low_obs = [img_id for img_id in recon.reg_image_ids()
               if recon.image(img_id).num_points3D < 50]
    if low_obs:
        for img_id in low_obs:
            if hasattr(recon, 'deregister_image'):
                recon.deregister_image(img_id)
            else:
                recon.deregister_frame(recon.image(img_id).frame_id)
        print(f"Removed {len(low_obs)} frames with <50 obs "
              f"({n_before}→{recon.num_reg_images()} images)")

    if recon.num_reg_images() < 2 or not recon.num_points3D():
        raise RuntimeError('Insufficient BA support after legacy filtering')
    opts = pycolmap.BundleAdjustmentOptions()
    opts.refine_focal_length = False; opts.refine_extra_params = False
    opts.refine_principal_point = False
    if hasattr(opts, 'ceres'):
        opts.ceres.loss_function_type = pycolmap.LossFunctionType.HUBER
        opts.ceres.loss_function_scale = 16.0
        opts.ceres.solver_options.max_num_iterations = args.max_iter
        opts.ceres.solver_options.function_tolerance = 1e-6
        opts.ceres.solver_options.min_relative_decrease = 1e-4
        opts.ceres.solver_options.initial_trust_region_radius = 1e4
    else:
        opts.loss_function_type = pycolmap.LossFunctionType.HUBER
        opts.loss_function_scale = 16.0
    pycolmap.bundle_adjustment(recon, opts)
    print(f"BA: {recon.num_points3D()} points, {recon.num_reg_images()} images")

    # Point cloud coloring
    if not args.skip_point_coloring:
        from PIL import Image as PILImg
        img_cache = {}
        for pid, pt3d in recon.points3D.items():
            els = pt3d.track.elements
            if len(els) == 0: continue
            img_id = els[0].image_id; p2d_idx = els[0].point2D_idx
            img_obj = recon.image(img_id)
            if p2d_idx >= img_obj.num_points3D: continue
            kp_x, kp_y = img_obj.points2D[p2d_idx].xy
            i = img_id - 1
            if i not in img_cache:
                img_cache[i] = np.array(PILImg.open(str(img_dir / img_names[i])).convert('RGB'))
            h, w = img_cache[i].shape[:2]
            x = np.clip(int(round(kp_x)), 0, w - 1)
            y = np.clip(int(round(kp_y)), 0, h - 1)
            pt3d.color = img_cache[i][y, x].astype(np.uint8)

    recon.write(out_dir)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Saved to {out_dir}/")

    # 12. Evaluate ─────────────────────────────────────────────────────────────
    if not args.no_gt:
        evaluate_ate(out_dir, ext_all, img_names, scene)


if __name__ == "__main__":
    main()

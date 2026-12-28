"""Cumulative comparisons on frozen observations and common GT associations."""
import argparse
import json
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
import pycolmap
import torch

from run_ba import build_colmap_model, init_3d_points
from utils import colmap
from utils.global_v2 import model, report
from utils.global_v2.pipeline import publish
from utils.global_v2.scene import calibration, sha, transform


def _require(path, checksum):
    if sha(path) != checksum:
        raise ValueError(f'Checksum mismatch in {path}')


def _read_run(path, base=None):
    meta = json.loads((path / 'run.json').read_text())
    if base is not None:
        for key in ('names', 'views', 'ids', 'K', 'radial', 'A_feature', 'A_depth', 'wh',
                    'predictions_sha256', 'manifest_sha256', 'frontend', 'pairs_sha256',
                    'cache_sha256'):
            if meta[key] != base[key]:
                raise ValueError(f'Run mismatch for {key} in {path}')
    _require(path / 'pairs.json', meta['pairs_sha256'])
    _require(path / 'matches.json', meta['cache_sha256'])
    cache = json.loads((path / 'matches.json').read_text())
    _require(path / 'matches.npz', cache['sha256'])
    info = cache['identity']
    for cached, field in [('predictions', 'predictions_sha256'), ('manifest', 'manifest_sha256'),
                          ('view_ids', 'ids'), ('K', 'K'), ('radial', 'radial'),
                          ('A_feature', 'A_feature'), ('A_depth', 'A_depth'), ('native_wh', 'wh')]:
        if info[cached] != meta[field]:
            raise ValueError(f'Cache mismatch for {field}')
    if info['pairs'] != json.loads((path / 'pairs.json').read_text()):
        raise ValueError('Candidate list differs from frozen matching cache')
    for row in meta['stages']:
        file = path / row['file']
        if file.parent != path:
            raise ValueError('Expected a local snapshot')
        _require(file, row['sha256'])
    return meta, cache


def _stage(meta, name):
    return next(row for row in meta['stages'] if row['stage'] == name)


def _snapshot(path, meta, name):
    with np.load(path / _stage(meta, name)['file'], allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _model_poses(path, meta):
    cameras, images, points = model.read_checked(path)
    by_name = {v.name: v for v in images.values()}
    if not set(by_name) <= set(meta['names']):
        raise ValueError(f'Unknown image in {path}')
    poses = {}
    for i, name in enumerate(meta['names']):
        if name not in by_name:
            continue
        image = by_name[name]
        camera = cameras[image.camera_id]
        K, k = calibration(camera)
        if (not np.allclose(K, meta['K'][i], atol=1e-6, rtol=0) or k != meta['radial'][i]
                or [camera.width, camera.height] != meta['wh'][i]):
            raise ValueError(f'Calibration mismatch at {path}/{name}')
        R = image.qvec2rotmat()
        poses[name] = (R, -R.T @ image.tvec)
    summary = dict(tracks=len(points), observations=sum(len(p.image_ids) for p in points.values()),
                   images_sha256=sha(path / 'images.bin'))
    return poses, summary


def _legacy_ba(args, meta, keypoints, masks, name, output):
    """Use the same feature grid and depth sampling as the frozen legacy frontend."""
    start = time.perf_counter()
    state = _snapshot(args.run, meta, name)
    R, C = state['Rc'], state['Cc']
    ext = np.concatenate((R, -R @ C[..., None]), axis=2)
    wh = np.asarray(meta['wh'])
    K = np.asarray(meta['K'])
    A = np.asarray(meta['A_feature'])
    fwh = np.rint(A[:, [0, 1], [0, 1]] * wh).astype(int)
    if (meta['rig'] or np.any(meta['radial']) or np.any(wh != wh[0]) or
            np.any(fwh != fwh[0]) or np.any(A[:, :2, 2])):
        raise ValueError('Legacy replay requires independent cameras and uniform, uncropped PINHOLE grids')
    W, H = map(int, fwh[0])
    raw = state['observations']
    ends = state['ends']
    if not len(ends) or ends[-1] != len(raw) or np.any(np.diff(np.r_[0, ends]) < 2):
        raise ValueError('Invalid observation table')
    coords = [transform(affine, points) for affine, points in zip(A, keypoints)]
    tracks = {}
    for p, observations in enumerate(np.split(raw, ends[:-1])):
        for i, f in observations:
            if not (0 <= i < len(coords) and 0 <= f < len(coords[i]) and masks[i][f]):
                raise ValueError('Invalid raw feature reference')
        tracks[p] = [(i, coords[i][f]) for i, f in observations]
    if name == 'tracks':
        with np.load(args.scene / 'predictions.npz', allow_pickle=False) as data:
            if list(map(str, data['image_names'])) != meta['names']:
                raise ValueError('Prediction order mismatch')
            depth = data['depth'][0, ..., 0]
            conf = data['depth_conf'][0]
        if not np.allclose(np.array(meta['A_depth'])[:, :2, 2], 0) or not np.allclose(
                np.array(meta['A_depth'])[:, [0, 1], [0, 1]] * wh, depth.shape[1:][::-1]):
            raise ValueError('Legacy depth replay requires an uncropped depth grid')
        estimate = 4 * (depth.nbytes + conf.nbytes) + len(R)*W*H*16 + len(raw)*1024
        if estimate > args.memory_mb * 2**20:
            raise MemoryError('Legacy feature-grid interpolation exceeds --memory_mb')
        def resize(a):
            x = torch.as_tensor(a[:, None], dtype=torch.float32)
            return torch.nn.functional.interpolate(x, size=(H, W), mode='bilinear',
                                                   align_corners=False)[:, 0].numpy()
        structure = init_3d_points(tracks, A @ K, ext, resize(depth), resize(conf), W, H)
    else:
        if len(state['X']) != len(tracks):
            raise ValueError('Missing GP coordinates')
        structure = {i: dict(X=x, obs=tracks[i]) for i, x in enumerate(state['X'])}
    if not structure:
        raise ValueError('No valid points for intermediate BA')
    gids = meta['camera_ids']
    grouped = {gid: tuple(k[[0, 1, 0, 1], [0, 1, 2, 2]]) for gid, k in zip(gids, K)}
    original = {gid: colmap.Camera(gid, 'PINHOLE', *wh[0], np.array(params))
                for gid, params in grouped.items()}
    cams, imgs, pts = build_colmap_model(structure, gids, grouped, ext, meta['names'],
                                         K, *wh[0], W, H, original)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        colmap.write_model(cams, imgs, pts, tmp, ext='.bin')
        recon = pycolmap.Reconstruction()
        recon.read_binary(tmp)
    weak = [i for i in recon.reg_image_ids() if recon.image(i).num_points3D < 50]
    for i in weak:
        if hasattr(recon, 'deregister_image'):
            recon.deregister_image(i)
        else:
            recon.deregister_frame(recon.image(i).frame_id)
    if recon.num_reg_images() < 2 or not recon.num_points3D():
        raise RuntimeError('Insufficient support after the legacy 50-observation filter')
    opts = pycolmap.BundleAdjustmentOptions()
    opts.refine_focal_length = opts.refine_extra_params = opts.refine_principal_point = False
    opts.ceres.loss_function_type = pycolmap.LossFunctionType.HUBER
    opts.ceres.loss_function_scale = 16.
    opts.ceres.solver_options.max_num_iterations = 150
    opts.ceres.solver_options.function_tolerance = 1e-6
    opts.ceres.solver_options.min_relative_decrease = 1e-4
    opts.ceres.solver_options.initial_trust_region_radius = 1e4
    config = pycolmap.BundleAdjustmentConfig()
    for i in recon.reg_image_ids():
        config.add_image(i)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    adjuster = pycolmap.create_default_bundle_adjuster(opts, config, recon)
    summary = adjuster.solve()
    if not summary.is_solution_usable():
        raise RuntimeError(summary.brief_report())
    output.mkdir()
    recon.write(str(output))
    poses, stats = _model_poses(output, meta)
    stats.update(seconds=time.perf_counter()-start, solver='PyCOLMAP Ceres Huber 16px',
                 version=pycolmap.__version__, weak_views_removed=len(weak),
                 summary=summary.brief_report(), source_stage=name,
                 source_sha256=_stage(meta, name)['sha256'])
    return poses, stats


def _evaluate(meta, models, gt_path, output, provenance, memory_mb=16384):
    gt = report.references(gt_path)
    names = meta['names']
    common = set(gt).intersection(*(set(x[0]) for x in models.values()))
    if len(common) < 3:
        raise ValueError('Need at least three common registered GT views')
    gt = {name: gt[name] for name in names if name in common}
    rows, views, pairs = [], [], []
    for label, (pred, info) in models.items():
        # Keep the full timestamp grid when assessing temporal adjacency. Missing
        # views are not used for alignment, scoring or constructing new neighbors.
        R, C = [np.array(items) for items in zip(*(pred.get(n, (np.eye(3), np.zeros(3)))
                                                  for n in names))]
        stats, details, temporal = report.evaluate(
            names, meta['views'], R, C, gt, memory_mb=memory_mb
        )
        if stats['evaluation'] not in ('ok', 'global rotation unobservable'):
            raise ValueError(f'Degenerate comparison for {label}')
        rows.append(dict(stage=label, input=len(names), available=len(pred),
                         coverage=len(pred)/len(names), **info, **stats))
        for i, name in enumerate(names):
            views.append(dict(stage=label, name=name, available=name in pred, common=name in common,
                              **details.get(i, {})))
        pairs.extend(dict(stage=label, **v) for v in temporal)
        angles = (f"rot median {stats['rotation_median_deg']:.6g} p90 {stats['rotation_p90_deg']:.6g}"
                  if stats['global_rotation_observable'] else stats['evaluation'])
        print(f"{label:25} {len(common):4} Sim3 ATE {stats['sim3_ate']:.7g} "
              f"SE3 ATE {stats['se3_ate']:.7g} {angles}")
    report.write_csv(output/'stages.csv', rows, ['stage'])
    report.write_csv(output/'views.csv', views, ['stage', 'name'])
    report.write_csv(output/'adjacent.csv', pairs,
                     ['stage', 'device', 'sensor', 'first', 'second', 'dt', 'translation', 'rotation_deg'])
    report.dump(output/'comparison.json', dict(provenance=provenance, common_names=list(gt),
                gt_sha256=sha(gt_path/'images.bin'), units='reference units', stages=rows,
                views=views, adjacent=pairs))


def compare(args):
    meta, cache = _read_run(args.run)
    _require(args.scene/'predictions.npz', meta['predictions_sha256'])
    if args.memory_mb <= 0:
        raise ValueError('Memory budget must be positive')
    for file in (args.scene/'predictions.npz', args.run/'matches.npz'):
        with zipfile.ZipFile(file) as archive:
            if sum(i.file_size for i in archive.infolist()) * 3 > args.memory_mb * 2**20:
                raise MemoryError(f'Archive and temporary buffers exceed --memory_mb: {file}')
    identity = cache['identity']
    if [n for n, _ in identity['images']] != meta['names']:
        raise ValueError('Cached image order does not match the run')
    for name, digest in identity['images']:
        _require(args.scene/'images'/name, digest)
    provenance = dict(matches_sha256=cache['sha256'], predictions_sha256=meta['predictions_sha256'],
                      pairs_sha256=meta['pairs_sha256'], run_sha256=sha(args.run/'run.json'),
                      frozen_controls={})
    models = {}
    def saved(label, src, data, key):
        row = _stage(data, key)
        state = _snapshot(src, data, key)
        poses = dict(zip(data['names'], zip(state['Rc'], state['Cc'])))
        switches = ','.join(x for x in ('no_gp','no_ra','no_completion','no_refine','direct_ba')
                            if data['config'].get(x))
        models[label] = (poses, dict(options=switches, source_stage=key, source_sha256=row['sha256'],
                                     tracks=row['tracks'], observations=row['observations'],
                                     status=row['status'], pose_source=row['pose_source']))

    saved('prediction', args.run, meta, 'prediction')
    for label, path in [('legacy', args.legacy), ('legacy_visual_ra', args.legacy_ra)]:
        _require(path/'matches.json', meta['cache_sha256'])
        _require(path/'matches.npz', cache['sha256'])
        _require(path/'candidate_pairs.txt', sha(args.run/'candidate_pairs.txt'))
        ra = path/'legacy_visual_ra.json'
        if ra.is_file() != (label == 'legacy_visual_ra'):
            raise ValueError('Wrong legacy RA variant')
        if ra.is_file() and not np.allclose(json.loads(ra.read_text())['change_deg'],
                                            _stage(meta,'ra')['stats']['change_deg']):
            raise ValueError('RA rotation adjustments differ')
        models[label] = _model_poses(path, meta)
    variants = {}
    for extra in args.variant:
        label, path = extra.split('=', 1)
        if not label or label in variants:
            raise ValueError('Invalid variant label')
        aux, _ = _read_run(Path(path), meta)
        for option, frozen_stage in [('no_gp', 'prefilter'), ('no_completion', 'first')]:
            if aux['config'][option]:
                digest = _stage(meta, frozen_stage)['sha256']
                if _stage(aux, frozen_stage)['sha256'] != digest:
                    raise ValueError(f'Variant {label} has a different {frozen_stage} snapshot')
                provenance['frozen_controls'][label] = dict(stage=frozen_stage, sha256=digest)
        variants[label] = Path(path), aux
    with publish(args.output) as dest:
        if args.report_only:
            previous = json.loads((args.report_only/'comparison.json').read_text())
            for field in ('matches_sha256', 'predictions_sha256', 'pairs_sha256', 'run_sha256'):
                if previous['provenance'][field] != provenance[field]:
                    raise ValueError(f'Intermediate models use different {field}')
            provenance['reused_comparison_sha256'] = sha(args.report_only/'comparison.json')
        else:
            with np.load(args.run/'matches.npz', allow_pickle=False) as data:
                kp = np.split(data['xy'], data['kp_end'][:-1])
                valid = np.split(data['valid'], data['kp_end'][:-1])
        for name, label in [('tracks', 'cycles_legacy_ba'), ('post_gp', 'gp_legacy_ba')]:
            if args.report_only:
                stage = _stage(previous, label)
                _require(args.report_only/label/'images.bin', stage['images_sha256'])
                if stage['source_sha256'] != _stage(meta, name)['sha256']:
                    raise ValueError(f'Changed input to {label}')
                poses, stats = _model_poses(args.report_only/label, meta)
                stats.update(source_stage=name, source_sha256=stage['source_sha256'], status='reused')
                models[label] = poses, stats
            else:
                models[label] = _legacy_ba(args, meta, kp, valid, name, dest/label)
        for key in ('full', 'refine', 'export'):
            saved(key, args.run, meta, key)
        for label, (path, aux) in variants.items():
            if label in models:
                raise ValueError('Variant label collides with a cumulative stage')
            saved(label, path, aux, 'export')
        _evaluate(meta, models, args.gt_model or args.scene/'sparse/1', dest, provenance, args.memory_mb)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ('scene', 'run', 'legacy', 'legacy_ra', 'output'):
        p.add_argument('--'+option, required=True, type=Path)
    p.add_argument('--gt_model', type=Path, help='Reference for evaluation only, defaults to scene/sparse/1')
    p.add_argument('--variant', action='append', default=[], metavar='LABEL=RUN')
    p.add_argument('--report_only', type=Path, help='Read both intermediate BA models from this comparison')
    p.add_argument('--memory_mb', type=int, default=16384)
    compare(p.parse_args())


if __name__ == '__main__':
    main()

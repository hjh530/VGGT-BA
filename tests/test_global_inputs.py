"""Input contracts for global_v2. No network, weights or GT required."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation

from utils import colmap
from utils.global_v2 import matching, model
from utils.global_v2.scene import Scene, calibration, transform
from utils.global_v2.tracks import depth_weights


def _scene_files(tmp_path):
    names = ["Terr_b.png", "z.png", "a.png", "Terr_c.png"]
    (tmp_path / "images").mkdir()
    for name in names:
        Image.new("RGB", (80, 60), (10, 20, 30)).save(tmp_path / "images" / name)
    ext = np.tile(np.eye(4)[:3], (1, 4, 1, 1))
    ext[0, :, 0, 3] = np.arange(4) * -0.1
    K = np.tile([[30.0, 0.0, 20.0], [0.0, 31.0, 15.0], [0.0, 0.0, 1.0]], (1, 4, 1, 1))
    K[0, :, 0, 0] = [27.0, 29.0, 31.0, 33.0]
    d = np.full((1, 4, 30, 40, 1), 2.0, dtype=np.float32)
    d[0, 0, 0, 1, 0] = 4.0
    d[0, 0, 0, 2, 0] = 0.0
    conf = np.full(d.shape[:-1], 2.0, dtype=np.float32)
    conf[0, 0, 2, 2] = 8.0
    np.savez(
        tmp_path / "predictions.npz",
        image_names=names,
        extrinsics=ext,
        intrinsics=K,
        depth=d,
        depth_conf=conf,
    )
    args = SimpleNamespace(
        scene=tmp_path,
        memory_mb=100,
        manifest=None,
        intrinsics_model=None,
        confidence="auto",
        score_scale=2.0,
        sp_res=72,
    )
    return args, names


def _set_manifest(args, **manifest):
    args.manifest = args.scene / "manifest.json"
    args.manifest.write_text(json.dumps(manifest))


def _calibration(folder, names):
    folder.mkdir(parents=True)
    cams = {
        71: colmap.Camera(71, "SIMPLE_RADIAL", 80, 60, np.array([70.0, 40.0, 30.0, 0.08])),
        12: colmap.Camera(12, "SIMPLE_PINHOLE", 80, 60, np.array([63.0, 40.0, 30.0])),
        19: colmap.Camera(19, "PINHOLE", 80, 60, np.array([60.0, 61.0, 40.0, 30.0])),
    }
    images = {}
    for name, image_id, cam in zip(reversed(names), [21, 3, 51, 13], [12, 19, 71, 12]):
        images[image_id] = colmap.Image(
            image_id,
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.array([3.0, 1.0, 2.0]),
            cam,
            name,
            np.empty((0, 2)),
            np.empty(0, dtype=np.int64),
        )
    colmap.write_model(cams, images, {}, str(folder), ext=".bin")
    return cams


def test_prediction_medians_and_independent_default_even_if_gt_exists(tmp_path):
    args, names = _scene_files(tmp_path)
    _calibration(tmp_path / "sparse/1", names)
    scene = Scene(args)
    assert not scene.explicit and not scene.rig and not scene.metric
    np.testing.assert_array_equal(scene.body, np.arange(4))
    np.testing.assert_allclose(scene.K[:, 0, 0], 60.0)
    assert scene.calibration_stats["1"]["std"][0] > 0.0
    np.testing.assert_allclose(scene.C[:, 0], np.arange(4) * 0.1)
    np.testing.assert_array_equal(scene.features, np.tile([72, 54], (4, 1)))
    np.testing.assert_allclose(scene.Kf, scene.Af @ scene.K)
    np.testing.assert_allclose(scene.Kd, scene.Ad @ scene.K)


def test_non_contiguous_ids_names_calibration_and_both_reference_directions(tmp_path):
    args, names = _scene_files(tmp_path)
    args.intrinsics_model = tmp_path / "calibration"
    source = _calibration(args.intrinsics_model, names)
    scene = Scene(args)
    np.testing.assert_array_equal(scene.ids, [13, 51, 3, 21])
    np.testing.assert_array_equal(scene.cam_ids, [12, 71, 19, 12])
    np.testing.assert_allclose(scene.C[:, 0], np.arange(4) * 0.1)  # Never use calibration poses.
    points = np.array([[0.0, 0.0, 3.0], [0.4, 0.1, 4.0]])
    scene.kp = []
    for i, center in enumerate(scene.C):
        xyz = (points - center) @ scene.R[i].T
        uv = scene.project(i, xyz)
        scene.kp.append(uv)
        np.testing.assert_allclose(scene.rays(i, uv), xyz / np.linalg.norm(xyz, axis=1)[:, None])
    tracks = [[(i, f) for i in range(4)] for f in range(2)]
    out = tmp_path / "output"
    out.mkdir()
    assert model.export(scene, scene.R, scene.C, points, tracks, out, True)["validated"]
    cams, ims, pts = model.read_checked(out)
    assert set(cams) == set(source) and set(ims) == set(scene.ids)
    for cid, cam in cams.items():
        assert cam.model == source[cid].model
        np.testing.assert_array_equal(cam.params, source[cid].params)
    for pid, point in pts.items():
        for im, f in zip(point.image_ids, point.point2D_idxs):
            assert ims[im].point3D_ids[f] == pid
    pts[1].point2D_idxs[0] = 1
    colmap.write_points3D_binary(pts, out / "points3D.bin")
    with pytest.raises(ValueError, match="reference"):
        model.read_checked(out)


@pytest.mark.parametrize(
    "lens,params",
    [
        ("SIMPLE_RADIAL", [55.0, 40.0, 30.0]),
        ("SIMPLE_PINHOLE", [55.0, 40.0, 30.0, 0.1]),
        ("PINHOLE", [55.0, 40.0, 30.0]),
        ("OPENCV", [55.0, 55.0, 40.0, 30.0, 0.0, 0.0, 0.0, 0.0]),
    ],
)
def test_invalid_camera_layout_rejected(lens, params):
    with pytest.raises(ValueError):
        calibration(colmap.Camera(1, lens, 80, 60, params))


def test_depth_affine_camera_z_and_monotone_confidence(tmp_path):
    args, names = _scene_files(tmp_path)
    A = [[0.5, 0.0, -2.0], [0.0, 0.5, -1.0], [0.0, 0.0, 1.0]]
    _set_manifest(args, views=[dict(name=name, A_depth=A) for name in reversed(names)])
    scene = Scene(args)
    assert scene.names == names and scene.conf_mode == "score"
    np.testing.assert_allclose(scene.K[0, :2, 2], [44.0, 32.0])
    uv = np.array([[5.0, 3.0], [7.0, 3.0], [9.0, 3.0], [1.0, 3.0], [9.0, 7.0]])
    np.testing.assert_allclose(transform(scene.Ad[0], uv)[0], [0.5, 0.5])
    z, p = scene.depth_samples(0, uv)
    np.testing.assert_allclose(z[:2], [2.0, 4.0])
    assert np.isnan(z[2:4]).all()  # zero depth and cropped-out sample
    np.testing.assert_allclose(p[[0, 4]], [0.5, 0.8])
    w = depth_weights(z, p)
    assert w[0] / w[1] == pytest.approx(4.0)
    args.confidence = "probability"
    with pytest.raises(ValueError, match="robability"):
        Scene(args)
    args.confidence = "none"
    _, p = Scene(args).depth_samples(0, uv)
    np.testing.assert_array_equal(p, np.ones(len(uv)))


@pytest.mark.parametrize("bad", ["duplicate_name", "duplicate_id", "bad_affine", "overspend"])
def test_invalid_input_is_rejected(tmp_path, bad):
    args, names = _scene_files(tmp_path)
    records = [dict(name=name, view_id=i * 11 + 7) for i, name in enumerate(names)]
    if bad == "duplicate_name":
        records[1]["name"] = names[0]
    elif bad == "duplicate_id":
        records[1]["view_id"] = records[0]["view_id"]
    elif bad == "bad_affine":
        records[1]["A_depth"] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    else:
        args.memory_mb = 0
    _set_manifest(args, views=records)
    with pytest.raises(MemoryError if bad == "overspend" else ValueError):
        Scene(args)


def test_rig_synchronization_extrinsics_and_lever_arm(tmp_path):
    args, names = _scene_files(tmp_path)
    args.intrinsics_model = tmp_path / "calibration"
    _calibration(args.intrinsics_model, names)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", 20.0, degrees=True).as_matrix()
    lever = np.array([0.13, 0.04, 0.01])
    T[:3, 3] = -T[:3, :3] @ lever
    rig = dict(units="m", T_CB=dict(front=np.eye(4).tolist(), right=T.tolist()))
    records = [
        dict(
            name=name,
            sensor_id=("right" if i % 2 else "front"),
            device_id="A",
            body_id=100 + i // 2,
            timestamp=float(i // 2),
        )
        for i, name in enumerate(names)
    ]
    _set_manifest(args, views=list(reversed(records)), rig=rig, units="m")
    body = np.tile(np.eye(4), (2, 1, 1))
    body[1, :3, :3] = Rotation.from_euler("z", 30.0, degrees=True).as_matrix()
    body[1, :3, 3] = [-0.4, -0.1, 0.2]
    ext = np.stack([body[0], T @ body[0], body[1], T @ body[1]])[:, :3]
    with np.load(tmp_path / "predictions.npz") as pred:
        save = dict(pred)
    np.savez(tmp_path / "predictions.npz", **dict(save, extrinsics=ext[None]))
    scene = Scene(args)
    assert scene.rig and scene.metric
    np.testing.assert_array_equal(scene.body, [0, 0, 1, 1])
    np.testing.assert_allclose(scene.R, body[:, :3, :3], atol=1e-12)
    assert not scene.C.flags.writeable and not scene.R.flags.writeable
    R, C = scene.camera_poses(scene.R, scene.C)
    np.testing.assert_allclose(R, ext[:, :, :3], atol=1e-12)
    np.testing.assert_allclose(-np.einsum("nij,nj->ni", R, C), ext[:, :, 3], atol=1e-12)
    np.testing.assert_allclose(C[3] - C[2], scene.R[1].T @ lever, atol=1e-12)
    _set_manifest(args, views=records, rig=rig, units="model")
    with pytest.raises(ValueError):
        Scene(args)
    rig.pop("units")
    _set_manifest(args, views=records, rig=rig)
    with pytest.raises(ValueError):
        Scene(args)


def _prior(n=42):
    return SimpleNamespace(
        metric=False,
        R=np.tile(np.eye(3), (n, 1, 1)),
        C=np.column_stack((np.arange(n) * 0.1, np.zeros((n, 2)))),
        ids=np.arange(n) * 3 + 5,
        body=np.arange(n),
        views=[dict(sensor_id="s0", group="G", timestamp=float(i)) for i in range(n)],
        names=[f"frame-{n - i}.png" for i in range(n)],
        camera_poses=lambda R, C: (R, C),
    )


def test_forward_budget_applied_before_same_body_removal_no_refill():
    s = _prior()
    with pytest.raises(ValueError):
        matching.prior_pairs(s, None)
    s.body[1] = s.body[0]
    selected = matching.prior_pairs(s, 20.0)
    assert {j for i, j in selected if i == 0} == set(range(2, 40))
    assert sum(3 in pair for pair in selected) > 39


def test_prior_distance_angle_and_time_order():
    s = _prior(4)
    s.metric = True
    s.C[3, 0] = 10.01
    s.R[1] = Rotation.from_euler("x", 60.0, degrees=True).as_matrix()
    s.R[2] = Rotation.from_euler("x", 59.9, degrees=True).as_matrix()
    selected = matching.prior_pairs(s, None)
    assert (0, 1) not in selected and (0, 2) in selected and (0, 3) not in selected
    s = _prior()
    assert (0, 41) not in matching.prior_pairs(s, 20.0)
    s.views[0]["timestamp"] = 100.0
    selected = matching.prior_pairs(s, 20.0)
    # Frame 41 now sees frame 0 as its only later candidate.
    assert (0, 41) in selected and (0, 1) in selected


def test_undirected_budget_does_not_reject_loop_union(tmp_path):
    s = _prior(46)
    fixed = tmp_path / "pairs.txt"
    loops = tmp_path / "loops.txt"
    base = [f"{s.names[0]} {s.names[i]}\n" for i in range(1, 40)]
    fixed.write_text("".join(base))
    loops.write_text("".join([f"{s.names[i]} {s.names[0]}\n" for i in range(39, 46)] * 2))
    args = SimpleNamespace(pairs_file=fixed, loops=loops, pair_mode="geometry")
    sources = matching.proposals(s, args)
    assert len(sources) == 45
    assert sources[0, 39] == ["fixed", "external_loop"]
    assert sources[0, 45] == ["external_loop"]
    fixed.write_text("".join(base) + f"{s.names[40]} {s.names[0]}\n")
    with pytest.raises(ValueError):
        matching.read_list(fixed, s.names, cap=True)
    assert len(matching.read_list(fixed, s.names, cap=False)) == 40

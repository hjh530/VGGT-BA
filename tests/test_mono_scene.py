"""Monocular inputs, confidence encoding and native image masks."""

import numpy as np
from PIL import Image
import pytest

from test_global_inputs import _calibration, _scene_files, _set_manifest
from utils.global_v2.scene import Scene, sha
from utils.global_v2.tracks import depth_weights


def _mono(root):
    args, names = _scene_files(root)
    args.profile, args.features = "mono_raco", "raco-dedode-loma-r"
    return args, names


def _save_conf(root, values, encoding=None):
    path = root / "predictions.npz"
    with np.load(path, allow_pickle=False) as src:
        data = dict(src)
    if values is None:
        del data["depth_conf"]
    else:
        data["depth_conf"][:] = values[0]
        data["depth_conf"][0, 0, 0, : len(values)] = values
    if encoding is not None:
        data["confidence_mode"] = encoding
    np.savez(path, **data)


def test_independent_mono_poses_and_native_raco_grid(tmp_path):
    args, names = _mono(tmp_path)
    _calibration(tmp_path / "sparse/1", names)
    _set_manifest(args, views=[dict(name=name, body_id=12, timestamp=0) for name in names])
    s = Scene(args)
    assert not s.rig and not s.explicit
    np.testing.assert_array_equal(s.body, np.arange(4))
    np.testing.assert_allclose(s.C[:, 0], np.arange(4) / 10)
    np.testing.assert_allclose(s.K[:, 0, 0], 60)
    np.testing.assert_array_equal(s.features, s.sizes)
    np.testing.assert_allclose(s.Af, np.tile(np.eye(3), (4, 1, 1)))
    np.testing.assert_allclose(s.Kf, s.K)
    np.testing.assert_allclose(s.Kd, s.Ad @ s.K)
    assert not s.K.flags.writeable
    args.intrinsics_model = tmp_path / "calibration"
    _calibration(args.intrinsics_model, names)
    s = Scene(args)
    assert s.explicit
    np.testing.assert_allclose(s.K[:, 0, 0], [63, 70, 60, 63])
    np.testing.assert_allclose(s.C[:, 0], np.arange(4) / 10)
    args.features = "superpoint"
    np.testing.assert_array_equal(Scene(args).features, np.tile([72, 54], (4, 1)))


@pytest.mark.parametrize("key", ["rig", "relocation"])
def test_profile_rejects_rig_or_relocation(tmp_path, key):
    args, _ = _mono(tmp_path)
    _set_manifest(args, **{key: {"units": "m"}})
    with pytest.raises(ValueError, match="independent"):
        Scene(args)


@pytest.mark.parametrize(
    "mode, values, expected, resolved",
    [
        ("auto", [1, 2, 4], [0, 0.5, 0.75], "omega"),
        ("omega", [0, 2, 4], [0, 0.5, 0.75], "omega"),
        ("auto", [0, 0.01, 1], [0, 0.01, 1], "probability"),
        ("auto", [1, 1, 1], [1, 1, 1], "probability"),
        ("omega", [0, 0.25, 0.8], [0, 0.25, 0.8], "probability"),
        ("score", [1, 2, 4], [1 / 3, 1 / 2, 2 / 3], "score"),
        ("auto", [0.5, 2, 4], [0.2, 1 / 2, 2 / 3], "score"),
        ("none", [0, 2, 4], [1, 1, 1], "none"),
        ("auto", None, [1, 1, 1], "none"),
    ],
)
def test_confidence_shared_by_pairs_and_samples(tmp_path, mode, values, expected, resolved):
    args, _ = _mono(tmp_path)
    _save_conf(tmp_path, values)
    args.confidence = mode
    s = Scene(args)
    assert s.conf_mode == resolved and s.conf_mapping["formula"]
    if s.conf_mode == "none":
        assert s.conf is None
    else:
        np.testing.assert_allclose(s.conf[0, 0, :3], expected)
    uv = np.array([[1, 1], [3, 1], [5, 1]])
    _, p = s.depth_samples(0, uv)
    np.testing.assert_allclose(p, expected)
    np.testing.assert_allclose(depth_weights(np.full(3, 2.0), p), np.clip(expected, 0.05, 1) * 100)


def test_explicit_confidence_precedence_and_unmodified_global_default(tmp_path):
    args, _ = _mono(tmp_path)
    _save_conf(tmp_path, [1, 2, 4], "score")
    s = Scene(args)
    assert s.conf_mode == "score"
    assert s.conf_mapping["source"] == "predictions.confidence_mode"
    _set_manifest(args, confidence="omega")
    s = Scene(args)
    assert s.conf_mode == "omega" and s.conf_mapping["source"] == "manifest.confidence"
    args.confidence = "probability"
    with pytest.raises(ValueError, match="Probability"):
        Scene(args)
    args.confidence = "score"
    assert Scene(args).conf_mode == "score"
    args.profile, args.confidence = None, "auto"
    s = Scene(args)
    assert s.conf_mode == "score" and s.conf_mapping is None
    np.testing.assert_allclose(s.conf[0, 0, :3], [1, 2, 4])
    np.testing.assert_array_equal(s.features, np.tile([72, 54], (4, 1)))


def test_native_mask_data_and_digest(tmp_path):
    args, names = _mono(tmp_path)
    records = [dict(name=name) for name in names]
    records[2]["mask"] = "valid.png"
    path = tmp_path / "valid.png"
    _set_manifest(args, views=records[::-1])
    first = np.ones((60, 80), np.uint8)
    first[12, 15] = 0
    Image.fromarray(first).save(path)
    s = Scene(args)
    assert s.feature_masks[0] is None and s.feature_mask_sha256[2] == sha(path)
    assert s.feature_masks[2].dtype == bool and not s.feature_masks[2][12, 15]
    assert s.feature_masks[2][15, 12] and not s.feature_masks[2].flags.writeable
    Image.new("L", (80, 60), 255).save(path)
    assert s.feature_mask_sha256[2] != Scene(args).feature_mask_sha256[2]
    Image.new("L", (40, 30)).save(path)
    with pytest.raises(ValueError, match="mask"):
        Scene(args)

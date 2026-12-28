"""Monocular RaCo contracts without external models or GPU dependencies."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from utils.global_v2 import matching
from utils.global_v2.raco_frontend import SparseSampling, frontend_config, native_features
from utils.global_v2.scene import sha


NAME = "raco-dedode-loma-r"


def test_sparse_nms_has_three_pixel_radius_and_never_pads():
    config = frontend_config("mono_raco", NAME)
    assert config["max_candidates"] == 20000
    assert config["subpixel_sampling"] and config["nms_radius"] == 3
    assert config["nms_window"] == 7
    assert config["max_keypoints"] == 4096 and config["cells_short_side"] == 32
    assert config["filter_threshold"] == 0.05
    assert frontend_config(None, NAME)["max_keypoints"] == 8192
    assert frontend_config(None, NAME)["filter_threshold"] == 0.1
    assert frontend_config("mono_raco", "superpoint") == frontend_config(None, "superpoint")
    sampler = SparseSampling()
    sampler.conf = SimpleNamespace(max_num_keypoints=config["max_candidates"])
    prob = torch.zeros(1, 1, 12, 16)
    assert sampler._sampling(prob, 3).shape == (1, 0, 2)
    prob[0, 0, 5, [2, 5, 9]] = torch.tensor([1.0, 0.8, 0.7])
    torch.testing.assert_close(sampler._sampling(prob, 3), torch.tensor([[[2.0, 5.0], [9.0, 5.0]]]))
    many = torch.zeros(1, 1, 600, 600)
    many[0, 0, ::4, ::4] = 1
    kept = sampler._sampling(many, 3)
    assert kept.shape == (1, 20000, 2)
    torch.testing.assert_close(kept[0, :2], torch.tensor([[0.0, 0.0], [4.0, 0.0]]))


class Detector:
    def __init__(self, points):
        self.points = torch.as_tensor(points, dtype=torch.float32)

    def extract(self, image):
        p = self.points
        return dict(keypoints=p[None], ranker_scores=torch.arange(len(p))[None].float())


class Descriptor:
    def describe_keypoints(self, image, points):
        assert image.shape[-1] % 14 == image.shape[-2] % 14 == 0
        return {"descriptions": torch.ones(1, points.shape[1], 256)}


def test_budget_masks_and_rank_round_robin():
    config = frontend_config("mono_raco", NAME)
    image = torch.zeros(3, 320, 640)
    # Many scores in one 10x10 cell. Cell 1 still gets a turn before cell 0's second.
    x = torch.linspace(5, 9, 4300)
    points = torch.stack([x, x], dim=1)
    extra = [[10, 5], [4, 4], [3.999, 20], [636, 30], [12, 316], [20, 8], [float("nan"), 1]]
    mask = np.ones((320, 640), bool)
    mask[8, 20] = False
    detector = Detector(torch.cat([points, torch.tensor(extra)]))
    raw = native_features(detector, Descriptor(), image, mask, config)
    assert raw["keypoints"].shape == (1, 4096, 2)
    assert raw["descriptors"].shape == (1, 4096, 256)
    torch.testing.assert_close(
        raw["keypoints"][0, :3], torch.tensor([[4.0, 4.0], [10.0, 5.0], [9.0, 9.0]])
    )
    assert (raw["keypoints"][0, 2:, 0] < 10).all()
    mask[:] = False
    empty = native_features(detector, None, image, mask, config)
    assert empty["descriptors"].shape == (1, 0, 256)


def _scene(root):
    paths = [root / f"im{i}.png" for i in range(3)]
    for p in paths:
        Image.new("RGB", (64, 48)).save(p)
    m = np.tile(np.eye(3), (3, 1, 1))
    wh = np.tile([64, 48], (3, 1))
    return SimpleNamespace(
        profile="mono_raco",
        base=0,
        budget=lambda *_: None,
        paths=paths,
        names=[p.name for p in paths],
        pred=paths[0],
        ids=np.array([12, 4, 5]),
        cam_ids=[7, 7, 7],
        K=m.copy(),
        radial=np.zeros(3),
        sizes=wh,
        features=wh,
        Ad=m.copy(),
        Af=m.copy(),
        kp=[],
        feature_masks=[None, None, np.zeros((48, 64), bool)],
    )


class Matcher(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(()))
        self.cfg = SimpleNamespace(filter_threshold=threshold)

    def forward(self, p0, p1, d0, d1):
        # Coordinates are normalized against the unpadded 64x48 image.
        expected = torch.tensor([[[-0.75, -0.5], [0.5, -0.5]]])
        torch.testing.assert_close(p0, expected)
        torch.testing.assert_close(p1, expected)
        return {"scores": torch.tensor([[[0.05, 0.0], [0.0, 0.06]]])}


def _stub(name, device, *, mono_config):
    assert name == NAME and device == "cpu"
    detector = Detector([[8, 12], [20, 12], [48, 12]])

    class Holes(Descriptor):
        def describe_keypoints(self, image, points):
            out = super().describe_keypoints(image, points)
            assert image.shape[-2:] == (56, 70)
            out["descriptions"][0, 1, :] = float("nan")
            return out

    def mutual_filter(scores, threshold):
        assert threshold == 0.05
        vals, ids = scores.max(2)
        return torch.where(vals > threshold, ids, -1), None, vals, None

    return detector, Holes(), Matcher(mono_config["filter_threshold"]), mutual_filter


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(matching, "_frontend", _stub)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    s = _scene(tmp_path)
    args = SimpleNamespace(
        features=NAME,
        sp_res=1600,
        manifest=None,
        match_cache=None,
        pair_mode="geometry",
        pairs_file=None,
        prior_distance=None,
    )
    pairs = {(0, 1): ["geometry"], (0, 2): ["geometry"]}
    src = tmp_path / "source"
    src.mkdir()
    matches, _ = matching.raw_cache(s, args, pairs, src)
    assert matches[0, 2].shape == (0, 3)
    # Feature ID 1 has a bad descriptor. ID 2 must not be renumbered to 1.
    np.testing.assert_allclose(matches[0, 1], [[2, 2, 0.06]], atol=1e-8)
    assert not matches[0, 1].flags.writeable
    monkeypatch.setattr(matching, "_frontend", lambda *_a, **_kw: pytest.fail("unwanted extraction"))
    args.match_cache = src
    dest = tmp_path / "replay"
    dest.mkdir()
    return s, args, pairs, dest


def test_stable_feature_ids_empty_pair_and_complete_cache(cache):
    s, args, pairs, dest = cache
    matches, info = matching.raw_cache(s, args, pairs, dest)
    assert info["reused"] and len(s.kp[2]) == 0
    np.testing.assert_allclose(matches[0, 1], [[2, 2, 0.06]], atol=1e-8)
    assert matches[0, 2].shape == (0, 3)
    assert sha(dest / "matches.npz") == sha(args.match_cache / "matches.npz")


@pytest.mark.parametrize("key", ["profile", "transform", "mask", "weight", "pairs", "params"])
def test_cache_contract_rejects_changed_extraction(cache, key, monkeypatch):
    s, args, pairs, dest = cache
    if key == "profile":
        s.profile = None
    if key == "transform":
        s.Af[1, 0, 0] = 0.5
    if key == "mask":
        s.feature_masks[2][0, 0] = True
    if key == "weight":
        monkeypatch.setitem(matching.LOMA_WEIGHT_HASHES, "dad.pth", "changed")
    if key == "pairs":
        del pairs[0, 2]
    if key == "params":
        config = frontend_config("mono_raco", NAME)
        monkeypatch.setattr(matching, "frontend_config", lambda *_: dict(config, filter_threshold=0.06))
    with pytest.raises(ValueError, match="identity"):
        matching.raw_cache(s, args, pairs, dest)


@pytest.mark.parametrize("key", ["hole", "fractional", "rows", "offset", "border", "score"])
def test_cache_rejects_corruption_even_with_recomputed_checksum(cache, key):
    s, args, pairs, dest = cache
    f, j = args.match_cache / "matches.npz", args.match_cache / "matches.json"
    with np.load(f) as data:
        contents = dict(data)
    if key == "hole":
        contents["rows"][0, 0] = 1
    if key == "fractional":
        contents["rows"][0, 1] = 0.5
    if key == "rows":
        contents["rows"] = contents["rows"][:, :2]
    if key == "offset":
        contents["match_end"] = np.array([1])
    if key == "border":
        contents["xy"][2, 0] = 3.9
    if key == "score":
        contents["rows"][0, 2] = 0.05
    np.savez(f, **contents)
    j.write_text(json.dumps(dict(json.loads(j.read_text()), sha256=sha(f))))
    with pytest.raises(ValueError):
        matching.raw_cache(s, args, pairs, dest)


def test_missing_loma_model_reports_error_without_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("LOMA_R_WEIGHTS", str(tmp_path / "absent.pth"))
    with pytest.raises(FileNotFoundError, match="LoMa frontend weight"):
        matching._frontend(NAME, "cpu", mono_config=frontend_config("mono_raco", NAME))

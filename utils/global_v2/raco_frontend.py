"""Native-resolution RaCo selection and the pinned LoMa-R frontend contract."""

import numpy as np
import torch
from torch.nn import functional as F


# The loader verifies all four files. Reading a complete cache needs no networks.
LOMA_WEIGHT_HASHES = {
    "loma_R.pth": "ade1379fb52143da65c36730f24b69eaa49618bb277890c6d2a0fb1630d33d67",
    "raco.pth": "79f0d862bb41abedd8dda33a9b0120f4dcd619c43a90398175bad1a019192e3a",
    "dinov2_vitl14_pretrain.pth": "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
    "dad.pth": "7d827844649faf5213ba97e7adb43e16b936dd3d11ab2d0fc0d602c67fae781f",
}


def frontend_config(profile, name):
    if name == "superpoint":
        return dict(
            detector="SuperPoint",
            matcher="LightGlue",
            max_keypoints=8192,
            nms_radius=3,
            detection_threshold=0.005,
            filter_threshold=0.1,
        )
    if name != "raco-dedode-loma-r":
        raise ValueError(f"Unsupported global frontend {name}")
    mono = profile == "mono_raco"
    return dict(
        detector="RaCo",
        native_resolution=mono,
        max_candidates=20000 if mono else 16384,
        nms_radius=3 if mono else 1,
        nms_window=7 if mono else 3,
        subpixel_sampling=True,
        border_px=4 if mono else 0,
        cells_short_side=32,
        max_keypoints=4096 if mono else 8192,
        descriptor="DeDoDe-G 256D",
        descriptor_pad_multiple=14,
        matcher="LoMa-R",
        score="mutual maximum of row and column softmax product, strict >",
        filter_threshold=0.05 if mono else 0.1,
    )


class SparseSampling:
    """Override only RaCo's NMS sampler for unpadded single-image inference."""

    def _sampling(
        self, keypoint_probs, nms_radius, raw_logits=None, subpixel=False, subpixel_temp=None
    ):
        # Upstream's nms_radius is a kernel width and its fixed top-k may
        # select zeroed non-maxima. Use a true radius and only actual peaks.
        if keypoint_probs.shape[:2] != (1, 1):
            raise ValueError("Expected a single RaCo probability map")
        peaks = F.max_pool2d(keypoint_probs, 2 * nms_radius + 1, stride=1, padding=nms_radius)
        prob = keypoint_probs.flatten()
        idx = torch.where((prob == peaks.flatten()) & torch.isfinite(prob) & (prob > 0))[0]
        order = torch.argsort(prob[idx], descending=True, stable=True)
        idx = idx[order[: self.conf.max_num_keypoints]]
        width = keypoint_probs.shape[-1]
        xy = torch.stack([idx % width, idx // width], -1).float()[None]
        if subpixel and len(idx):
            from raco.raco import _compute_subpixel_offsets

            temperature = self.conf.subpixel_temp if subpixel_temp is None else subpixel_temp
            # Retain the official 3x3 soft-argmax patch size.
            xy += _compute_subpixel_offsets(raw_logits, idx[None], 3, temperature)
        return xy


def valid_native(points, wh, border, mask):
    """RaCo reports pixel centers in [0.5, W-0.5] x [0.5, H-0.5]."""
    keep = (np.isfinite(points) & (points >= border) & (points < np.asarray(wh) - border)).all(1)
    if mask is not None:
        if mask.shape != tuple(wh[::-1]) or mask.dtype != np.bool_:
            raise ValueError("Invalid native feature mask")
        x, y = np.floor(points[keep]).astype(np.int64).T
        keep[keep] = mask[y, x]
    return keep


def native_features(detector, descriptor, image, mask, config):
    from run_ba import describe_loma_r_keypoints, select_grid_keypoints

    raw = detector.extract(image)
    wh = image.shape[-2:][::-1]
    points = raw["keypoints"][0].cpu().numpy()
    rank = raw["ranker_scores"][0].cpu().numpy()
    valid = valid_native(points, wh, config["border_px"], mask)
    if "valid" in raw:
        valid &= raw["valid"][0].cpu().numpy().astype(bool)
    ids = np.flatnonzero(valid)
    order = select_grid_keypoints(
        points[ids], rank[ids], wh, config["cells_short_side"], config["max_keypoints"]
    )
    selected = raw["keypoints"][:, ids[order]]
    if len(order):
        desc = describe_loma_r_keypoints(descriptor, image, selected)
    else:
        desc = selected.new_empty((1, 0, 256))
    return {"keypoints": selected, "descriptors": desc}

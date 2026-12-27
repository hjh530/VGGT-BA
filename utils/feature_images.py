"""RGB inputs for feature matching, in a single unpadded pixel grid."""
import numpy as np
from PIL import Image
import torch


def feature_size(size, max_edge):
    width, height = size
    if min(width, height, max_edge) <= 0:
        raise ValueError("Image dimensions and feature long-edge cap must be positive")
    longest = max(size)
    if longest <= max_edge:
        return width, height
    return tuple(max(1, round(dim * max_edge / longest)) for dim in size)


def load_feature_images(paths, max_edge):
    """Keep smaller images pixel-exact. Camera scaling uses the actual output size."""
    images = []
    for path in paths:
        with Image.open(path) as source:
            size = feature_size(source.size, max_edge)
            if images and images[0].shape[-2:] != size[::-1]:
                raise ValueError("Mixed feature grids require separate camera transforms")
            if source.mode == "RGBA":
                source = Image.alpha_composite(Image.new("RGBA", source.size, "white"), source)
            rgb = source.convert("RGB")
            if size != rgb.size:
                rgb = rgb.resize(size, Image.Resampling.BICUBIC)
            images.append(torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255))
    if not images:
        raise ValueError("At least one image is required")
    return torch.stack(images)

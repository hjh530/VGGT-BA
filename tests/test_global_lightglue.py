"""Check the HW adapter through the bundled matcher's real normalization."""

import numpy as np
import pytest
import torch

from utils.feature_images import feature_size
from utils.global_v2.matching import _lightglue_resize
from utils.global_v2.scene import transform


@pytest.mark.parametrize("size", [(640, 480), (480, 640), (512, 512), (1291, 973)])
def test_xy_normalization_and_rounded_native_mapping(size):
    from lightglue.models.matchers.lightglue import LightGlue

    wh = np.array(feature_size(size, 640))
    if size[0] == 1291:
        assert tuple(wh) == (640, 482)
    else:
        assert tuple(wh) == size
    points = np.array([wh / 2, [0, 0], wh, [0.5, 0.5], wh - 0.5])
    A = np.diag([*(wh / size), 1.0])
    native = transform(np.linalg.inv(A), points)
    np.testing.assert_allclose(native[:3], [np.array(size) / 2, [0, 0], size])
    np.testing.assert_allclose(transform(A, native), points)
    net = LightGlue(dict(n_layers=1, flash=False)).eval()
    inputs = {}
    for k in range(2):
        inputs[f"keypoints{k}"] = torch.tensor(points[None], dtype=torch.float32)
        inputs[f"descriptors{k}"] = torch.zeros(1, len(points), 256)
        inputs[f"resize{k}"] = torch.as_tensor(_lightglue_resize(wh)[None])
    encoded = []
    net.posenc.register_forward_pre_hook(lambda _, args: encoded.append(args[0].numpy()))
    with torch.inference_mode():
        net(inputs)
    assert len(encoded) == 2
    for xy in encoded:
        np.testing.assert_array_equal(xy[0, 0], [0.0, 0.0])
        np.testing.assert_allclose(xy[0], (points - wh / 2) / (wh.max() / 2), atol=1e-7)

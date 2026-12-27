import numpy as np
import pytest
from PIL import Image

from utils.feature_images import feature_size, load_feature_images


@pytest.mark.parametrize("width,height", [(640,480), (752,480), (1600,901), (431,679)])
def test_under_cap_preserves_pixels_including_odd_dimensions(tmp_path, width, height):
    pixels = np.random.default_rng(4).integers(256, size=(height,width,3), dtype=np.uint8)
    name = tmp_path / 'image.png'
    Image.fromarray(pixels).save(name)
    actual = load_feature_images([name], 1600)[0].permute(1,2,0).numpy()
    np.testing.assert_array_equal(actual, pixels.astype(np.float32)/255)


@pytest.mark.parametrize("size,expected", [((3840,2160), (1600,900)), ((2400,3200), (1200,1600)),
                                            ((1601,1079), (1600,1078))])
def test_downscale_only_above_cap(tmp_path, size, expected):
    name = tmp_path / 'image.png'
    Image.new('RGB', size).save(name)
    assert feature_size(size, 1600) == expected
    assert load_feature_images([name], 1600).shape == (1, 3, *expected[::-1])


def test_non_positive_limit_is_rejected():
    with pytest.raises(ValueError):
        feature_size((640, 480), 0)

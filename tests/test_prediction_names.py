import numpy as np
import pytest

from utils.metrics import load_vggt


def test_prediction_file_defines_pose_order(tmp_path):
    images = tmp_path / 'images'
    images.mkdir()
    (images / 'unused.jpg').touch()
    poses = np.tile(np.eye(4)[:3], (1, 2, 1, 1))
    poses[0, 1, 0, 3] = 2.
    path = tmp_path / 'predictions.npz'
    np.savez(path, extrinsics=poses, image_names=['b.png', 'a.png'])
    loaded = load_vggt(path)
    assert list(loaded) == ['b.png', 'a.png']
    np.testing.assert_array_equal(loaded['a.png'][1], [2., 0., 0.])


def test_legacy_predictions_use_sorted_jpeg_names(tmp_path):
    images = tmp_path / 'images'
    images.mkdir()
    for name in ['b.jpg', 'a.JPG']:
        (images / name).touch()
    path = tmp_path / 'predictions.npz'
    np.savez(path, extrinsics=np.tile(np.eye(4)[:3], (1, 2, 1, 1)))
    assert list(load_vggt(path)) == ['a.JPG', 'b.jpg']


@pytest.mark.parametrize('names', [['a.png'], ['b.png', 'b.png']])
def test_prediction_names_must_be_unique_and_complete(tmp_path, names):
    path = tmp_path / 'predictions.npz'
    np.savez(path, extrinsics=np.tile(np.eye(4)[:3], (1, 2, 1, 1)), image_names=names)
    with pytest.raises(ValueError, match='unique image name'):
        load_vggt(path)

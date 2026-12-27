import numpy as np
from scipy.spatial.transform import Rotation
from utils.metrics import similarity, compute_metrics, umeyama


def test_w2c_direction_and_zero_baseline():
    centers = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    gt = np.tile(np.eye(4), (3, 1, 1))
    gt[:, :3, 3] = -centers
    rot = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    pred = gt.copy()
    pred[:, :3, :3] = rot
    pred[:, :3, 3] = -centers @ rot.T
    recovered = -pred[:, :3, 3] @ rot
    s, q, t = similarity(recovered, centers)
    np.testing.assert_allclose(s * recovered @ q.T + t, centers, atol=1e-14)
    r, d, m = compute_metrics(pred, gt, return_mask=True)
    np.testing.assert_allclose(r, 0, atol=1e-10)
    np.testing.assert_allclose(d, [30] * 6)
    assert m.all()
    gt[1] = gt[0]
    _, d, m = compute_metrics(pred, gt, return_mask=True)
    assert len(d) == 4 and (~m).sum() == 2


def test_known_sim3():
    x = np.random.default_rng(12).normal(size=(30, 3))
    q = Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix()
    y = 3 * x @ q.T + [3, 2, 4]
    np.testing.assert_allclose(umeyama(x.T, x.T)[0], 1.0)
    s, r, t = similarity(x, y)
    np.testing.assert_allclose(s, 3.0)
    np.testing.assert_allclose(r, q)
    np.testing.assert_allclose(t, [3, 2, 4])

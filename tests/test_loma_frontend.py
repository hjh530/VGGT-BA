import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from run_ba import (describe_loma_r_keypoints, loma_match_indices,
                    load_raco_dedode_loma_frontend)


class DummyLoMa(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.cfg = SimpleNamespace(filter_threshold=0.1)

    def forward(self, kpts0, kpts1, desc0, desc1):
        np.testing.assert_allclose(kpts0[0].cpu().numpy(), [[-1, -1], [0, 0], [.5, .5]])
        np.testing.assert_allclose(kpts1[0].cpu().numpy(), [[0, 0], [-1, -1]])
        assert desc0.shape == (1, 3, 256)
        assert desc1.shape == (1, 2, 256)
        return {'scores': torch.tensor([[[0.01, 0.9], [0.04, 0.02], [0.8, 0.02]]])}


class LoMaFrontendTest(unittest.TestCase):
    def test_descriptor_pads_to_vit_patch_multiple_without_moving_points(self):
        original = torch.rand(3, 480, 640)

        class Recorder:
            def describe_keypoints(self, image, points):
                assert image.shape == (1, 3, 490, 644)
                assert torch.equal(image[0, :, :480, :640], original)
                xy = (points[0, 0] + 1) * torch.tensor([644, 490]) / 2
                torch.testing.assert_close(xy, torch.tensor([320., 240.]))
                return {'descriptions': torch.ones((1, 1, 256))}

        result = describe_loma_r_keypoints(
            Recorder(), original, torch.tensor([[[320.0, 240.0]]]))
        self.assertEqual(result.shape, (1, 1, 256))

    def test_r_variant_rejects_partial_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            weight = Path(directory) / 'loma_R.pth'
            weight.write_bytes(b'truncated checkpoint')
            with patch.dict(os.environ, {'LOMA_R_WEIGHTS': str(weight)}):
                with self.assertRaises(ValueError):
                    load_raco_dedode_loma_frontend('cpu')

    def check_matches(self, filter_matches):
        args = (DummyLoMa(), filter_matches, np.array([[0, 0], [10, 20], [15, 30]]),
                np.array([[40, 15], [0, 0]]), np.zeros((3, 256)),
                np.zeros((2, 256)), (20, 40), (80, 30))
        result = loma_match_indices(*args)
        np.testing.assert_array_equal(result, [[0, 1], [2, 0]])
        pairs, scores = loma_match_indices(*args, return_scores=True)
        np.testing.assert_array_equal(pairs, result)
        np.testing.assert_allclose(scores, [.9, .8])

    def test_matching_returns_local_keypoint_indices(self):
        def filter_stub(scores, threshold):
            self.assertEqual(threshold, .1)
            self.assertEqual(scores.shape, (1, 3, 2))
            return torch.tensor([[1, -1, 0]]), None, torch.tensor([[.9, .04, .8]]), None

        self.check_matches(filter_stub)

    def test_official_loma_filter(self):
        source = Path(__file__).resolve().parents[1] / 'third_party/LoMa/src'
        with patch.object(sys, 'path', [str(source), *sys.path]):
            try:
                from loma.loma import filter_matches
            except ModuleNotFoundError as exc:
                if exc.name not in {'loma', 'cv2', 'torchvision', 'einops'}:
                    raise
                self.skipTest(f'Optional LoMa frontend dependency missing: {exc.name}')
            self.check_matches(filter_matches)


if __name__ == '__main__':
    unittest.main()

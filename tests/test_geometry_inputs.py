import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image

from run_ba import (export_db, group_intrinsics_at_resolution,
                    intrinsics_from_colmap_model, normalized_pair,
                    require_simple_preprocessing,
                    verify_ground_air_matches)
from utils.colmap import (Camera, Image as ColmapImage, write_cameras_binary,
                          write_images_binary, write_points3D_binary)


class GeometryInputsTest(unittest.TestCase):
    def test_intrinsics_model_maps_by_image_name_and_checks_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_cameras_binary({1: Camera(1, 'PINHOLE', 40, 20,
                                            np.array([30., 31., 20., 10.])),
                                  2: Camera(2, 'PINHOLE', 40, 20,
                                            np.array([50., 51., 20., 10.]))},
                                 str(root / 'cameras.bin'))
            images = {}
            for image_id, name, camera_id in ((1, 'b.jpg', 2), (2, 'a.jpg', 1)):
                images[image_id] = ColmapImage(
                    image_id, np.array([1., 0., 0., 0.]), np.zeros(3), camera_id,
                    name, np.empty((0, 2)), np.empty(0, dtype=np.int64))
            write_images_binary(images, str(root / 'images.bin'))
            write_points3D_binary({}, str(root / 'points3D.bin'))
            groups = intrinsics_from_colmap_model(
                root, ['a.jpg', 'b.jpg'], [1, 2], [(40, 20)] * 2)
            self.assertEqual(groups[1], (30., 31., 20., 10.))
            self.assertEqual(groups[2], (50., 51., 20., 10.))
            with self.assertRaisesRegex(ValueError, 'inconsistent intrinsics'):
                intrinsics_from_colmap_model(
                    root, ['a.jpg', 'b.jpg'], [1, 1], [(40, 20)] * 2)

    def test_reverse_pair_swaps_match_columns_in_database(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('a.jpg', 'b.jpg'):
                Image.new('RGB', (40, 20)).save(root / name)
            original = np.array([[1, 0], [0, 1]], dtype=np.int32)
            ci, cj, matched = normalized_pair(1, 0, original)
            self.assertEqual((ci, cj), (0, 1))
            np.testing.assert_array_equal(matched, [[0, 1], [1, 0]])
            cameras = {1: Camera(1, 'PINHOLE', 40, 20, np.array([30, 30, 20, 10]))}
            # export_db invokes verification; a minimal database is sufficient
            # to test pair IDs and match-column ordering without RANSAC.
            from unittest.mock import patch
            with patch.object(pycolmap, 'verify_matches'):
                export_db(root / 'database.db',
                          [np.array([[2., 3.], [6., 7.]]), np.array([[8., 9.], [10., 11.]])],
                          {(1, 0): original}, cameras, 40, 20, 2,
                          ['a.jpg', 'b.jpg'], str(root), [1, 1], {1: (30, 30, 20, 10)})
            with sqlite3.connect(root / 'database.db') as db:
                pair_id, rows, blob = db.execute('SELECT pair_id, rows, data FROM matches').fetchone()
                self.assertEqual(pair_id, 2147483647 + 2)
                np.testing.assert_array_equal(np.frombuffer(blob, dtype=np.uint32).reshape(rows, 2),
                                              [[0, 1], [1, 0]])
                self.assertEqual((root / 'database.pairs.txt').read_text(), 'a.jpg b.jpg\n')

    def test_intrinsics_scale_per_image_size(self):
        cameras = {1: (80., 60., 20., 10.), 2: (160., 120., 40., 20.)}
        k = group_intrinsics_at_resolution([1, 2], cameras, [(40, 20), (80, 40)], 20, 10)
        np.testing.assert_allclose(k[0], k[1])
        np.testing.assert_allclose(k[0], [[40, 0, 10], [0, 30, 5], [0, 0, 1]])

    def test_rejects_preprocessing_that_needs_crop_or_padding(self):
        with self.assertRaisesRegex(ValueError, 'Mixed image sizes'):
            require_simple_preprocessing([(6000, 4000), (4000, 3000)])
        with self.assertRaisesRegex(ValueError, 'center-cropped'):
            require_simple_preprocessing([(6000, 2000)])
        require_simple_preprocessing([(6000, 4000)] * 2)

    def test_essential_verification_keeps_consistent_and_rejects_short_pair(self):
        rng = np.random.default_rng(42)
        xyz = rng.uniform([-1, -1, 8], [1, 1, 12], (80, 3))
        intr = np.array([200., 200.])
        kp0 = xyz[:, :2] / xyz[:, 2, None] * intr + [320, 240]
        kp1 = (xyz[:, :2] - [1, 0]) / xyz[:, 2, None] * intr + [320, 240]
        kp1[65:] = rng.uniform([40, 40], [600, 440], (15, 2))
        pairs = np.column_stack((np.arange(80), np.arange(80)))
        verified = verify_ground_air_matches(
            {(0, 1): pairs, (0, 2): pairs[:10]}, [kp0, kp1, kp1],
            [1, 1, 1], {1: (200, 200, 320, 240)}, [(640, 480)] * 3,
            640, 480, max_error=2, min_inliers=20)
        self.assertNotIn((0, 2), verified)
        self.assertIn((0, 1), verified)
        self.assertGreaterEqual(len(verified[(0, 1)]), 60)
        self.assertLess(len(verified[(0, 1)]), 80)


if __name__ == '__main__':
    unittest.main()

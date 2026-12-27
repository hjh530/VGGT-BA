import unittest

import numpy as np

from run_ba import select_grid_keypoints


class RaCoGridSelectionTest(unittest.TestCase):
    def test_round_robin_by_rank_within_each_cell(self):
        points = np.array([[2, 2], [5, 5], [12, 3], [15, 5],
                           [2, 15], [13, 16], [3, 3]], dtype=float)
        scores = np.array([0.5, 0.1, 0.7, 0.3, 0.2, 0.8, 0.9])
        selected = select_grid_keypoints(points, scores, (20, 20),
                                         cells_short_side=2, max_keypoints=6)
        np.testing.assert_array_equal(selected, [6, 2, 4, 5, 0, 3])
        self.assertEqual(len(np.unique(selected)), 6)

    def test_rectangular_grid_clips_last_cell_and_excludes_invalid(self):
        points = np.array([[31.99, 19.99], [19.99, 19.99], [20, 0],
                           [32, 1], [-1, 0], [2, 2], [np.nan, 1]])
        scores = np.arange(len(points), dtype=float)
        selected = select_grid_keypoints(points, scores, (32, 20),
                                         cells_short_side=2)
        self.assertEqual(set(selected), {0, 1, 2, 5})
        self.assertEqual(selected[0], 5)

    def test_more_candidates_than_budget_and_sparse_cells(self):
        points = np.tile([[2., 2.]], (9000, 1))
        scores = np.arange(9000, dtype=float)
        selected = select_grid_keypoints(points, scores, (20, 20))
        self.assertEqual(len(selected), 8192)
        np.testing.assert_array_equal(selected[:3], [8999, 8998, 8997])
        self.assertEqual(selected[-1], 808)

    def test_rejects_misaligned_scores(self):
        with self.assertRaisesRegex(ValueError, 'aligned'):
            select_grid_keypoints([[1., 1.]], [], (20, 20))


if __name__ == '__main__':
    unittest.main()

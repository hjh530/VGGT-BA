"""CPU tests of the candidate graph, independent of the matcher and BA."""
import unittest

import numpy as np

from utils.pairs import generate_pairs, select_covisibility_pairs


def plane_scene(centers):
    """Pinhole cameras looking along +Z at the same plane, Z=4."""
    centers = np.asarray(centers, dtype=float)
    n = len(centers)
    if centers.ndim == 1:
        centers = np.column_stack((centers, np.zeros(n)))
    ext = np.tile(np.eye(4)[:3], (n, 1, 1))
    ext[:, :2, 3] = -centers
    k = np.array([[48., 0., 32.], [0., 48., 32.], [0., 0., 1.]])
    return dict(image_names=[f"{i:06d}.png" for i in range(n)],
                extrinsics=ext, intrinsics=np.tile(k, (n, 1, 1)),
                depth=np.full((n, 64, 64), 4., dtype=np.float32))


class PairSelectionTest(unittest.TestCase):
    def check_graph(self, pairs, n, cap, *, connected=True):
        self.assertEqual(len(pairs), len(set(pairs)))
        adj = [set() for _ in range(n)]
        for i, j in pairs:
            self.assertTrue(0 <= i < j < n)
            adj[i].add(j)
            adj[j].add(i)
        self.assertLessEqual(max(map(len, adj)), cap)
        if connected:
            seen = {0}
            stack = [0]
            while stack:
                for j in adj[stack.pop()] - seen:
                    stack.append(j)
                    seen.add(j)
            self.assertEqual(len(seen), n)
        return adj

    def test_dense_scene_default_cap_and_determinism(self):
        # 49 cameras each see all 48 others.
        scene = plane_scene([(x * .18, y * .18) for x in range(7) for y in range(7)])
        pairs = generate_pairs(**scene)
        self.check_graph(pairs, 49, 39)
        self.assertEqual(pairs, select_covisibility_pairs(**scene))
        self.assertEqual(pairs, generate_pairs(**scene))

    def test_reserve_capacity_for_bridge_between_dense_groups(self):
        # The two four-camera cliques would each exhaust a degree budget
        # of three. Only pair (3, 4) clears 10% overlap across the gap.
        scene = plane_scene([0., .3, .6, .9, 5.45, 5.75, 6.05, 6.35])
        pairs = generate_pairs(**scene, max_pairs_per_image=3)
        self.check_graph(pairs, 8, 3)
        self.assertIn((3, 4), pairs)

    def test_isolated_camera_fallback_respects_both_endpoints(self):
        scene = plane_scene([0., .3, .6, .9, 12.])
        pairs = generate_pairs(**scene, max_pairs_per_image=2,
                               ensure_nonisolated=False)
        adj = self.check_graph(pairs, 5, 2, connected=False)
        self.assertFalse(adj[4])
        pairs = generate_pairs(**scene, max_pairs_per_image=2)
        self.check_graph(pairs, 5, 2)

    def test_impossible_connectivity_never_overrides_cap(self):
        scene = plane_scene([0., .2, .5, .8, 1.])
        pairs = generate_pairs(**scene, max_pairs_per_image=1)
        self.check_graph(pairs, 5, 1, connected=False)
        self.assertTrue(pairs)

    def test_parallax_preferred_to_almost_identical_views(self):
        scene = plane_scene([0., .00001, .4, .40001])
        pairs = generate_pairs(**scene, max_pairs_per_image=1)
        self.check_graph(pairs, 4, 1, connected=False)
        self.assertTrue(pairs)
        self.assertTrue(all(i < 2 <= j for i, j in pairs))

    def test_baseline_and_parallax_are_independent_gates(self):
        # A 0.4-unit forward motion gives less parallax than the same
        # translation sideways. The wall stays at world Z=4 in both cases.
        lateral = plane_scene([0., .4])
        forward = plane_scene([0., 0.])
        forward["extrinsics"][1, 2, 3] = -.4
        forward["depth"][1] = 3.6
        for scene in (lateral, forward):
            scene["ensure_nonisolated"] = False
            self.assertEqual(generate_pairs(**scene), [(0, 1)])
            self.assertEqual(generate_pairs(**scene, min_baseline_ratio=.15), [])
        self.assertEqual(generate_pairs(**lateral, min_parallax_deg=3.5), [(0, 1)])
        self.assertEqual(generate_pairs(**forward, min_parallax_deg=3.5), [])

    def test_uniform_confidence_is_neutral_at_subpixel_projections(self):
        scene = plane_scene(np.random.default_rng(13).uniform(-1., 1., (15, 2)))
        options = dict(visibility_threshold=.60, ensure_nonisolated=False)
        pairs = generate_pairs(**scene, **options)
        self.assertTrue(pairs)
        ones = np.ones_like(scene["depth"])
        self.assertEqual(pairs, generate_pairs(**scene, **options, depth_conf=ones))

    def test_changing_monocular_scale_preserves_perfect_plane_geometry(self):
        scene = plane_scene(np.random.default_rng(8).uniform(-1., 1., (16, 2)))
        pairs = generate_pairs(**scene, max_pairs_per_image=4)
        self.check_graph(pairs, 16, 4)
        scene["extrinsics"][:, :, 3] *= 4
        scene["depth"] *= 4
        self.assertEqual(pairs, generate_pairs(**scene, max_pairs_per_image=4))

    def test_invalid_cap_cannot_bypass_the_limit(self):
        for cap in (0, -1, 40, 1.5, True):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                generate_pairs(**plane_scene([0., .5]), max_pairs_per_image=cap)

    def test_single_image(self):
        self.assertEqual(generate_pairs(**plane_scene([0.])), [])

    def test_legacy_candidate_pools_also_obey_cap(self):
        scene = plane_scene(np.linspace(-1., 1., 45))
        for mode in ('rules', 'auto', 'distance', 'exhaustive'):
            with self.subTest(mode=mode):
                self.check_graph(generate_pairs(**scene, mode=mode), 45, 39)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

from run_ba import read_fixed_pairs


class FixedPairsTest(unittest.TestCase):
    def test_limited_at_both_endpoints_and_no_reversed_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pairs.txt'
            names = [f'{i}.png' for i in range(41)]
            lines = [f'{i}.png 0.png\n' for i in range(1, 41)]
            path.write_text(''.join(lines[:39]))
            self.assertEqual(len(read_fixed_pairs(path, names)), 39)
            path.write_text(''.join(lines))
            with self.assertRaisesRegex(ValueError, 'exceeds 39'):
                read_fixed_pairs(path, names)
            path.write_text('1.png 0.png\n0.png 1.png\n')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                read_fixed_pairs(path, names)

    def test_preserves_pair_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pairs.txt'
            path.write_text('b.jpg c.jpg\na.jpg b.jpg\n')
            self.assertEqual(read_fixed_pairs(path, ['a.jpg', 'b.jpg', 'c.jpg']),
                             [(1, 2), (0, 1)])

    def test_rejects_unknown_or_duplicate_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pairs.txt'
            path.write_text('a.jpg b.jpg\na.jpg b.jpg\n')
            with self.assertRaises(ValueError):
                read_fixed_pairs(path, ['a.jpg', 'b.jpg'])
            path.write_text('a.jpg missing.jpg\n')
            with self.assertRaises(ValueError):
                read_fixed_pairs(path, ['a.jpg', 'b.jpg'])


if __name__ == '__main__':
    unittest.main()

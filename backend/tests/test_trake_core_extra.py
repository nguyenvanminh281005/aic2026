import unittest

import numpy as np

from backend.app.services.trake.core import dante_align


class BoundedAlignTests(unittest.TestCase):
    def test_unbounded_gap_matches_default(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            scores = rng.normal(size=(3, 40))
            pos = np.sort(rng.uniform(0, 100, 40))
            a = dante_align(scores, pos, lam=0.01)
            b = dante_align(scores, pos, lam=0.01, max_gap=1e9)
            self.assertAlmostEqual(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])

    def test_gap_is_respected(self):
        scores = np.asarray([[1.0, 0, 0, 0], [0, 0, 0, 1.0]])
        pos = np.asarray([0.0, 1.0, 2.0, 30.0])
        _, path = dante_align(scores, pos, lam=0.0, max_gap=5.0)
        self.assertLessEqual(pos[path[1]] - pos[path[0]], 5.0)


if __name__ == "__main__":
    unittest.main()

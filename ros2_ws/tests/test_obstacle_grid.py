import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from obstacle_grid import ObstacleGrid


class TestGrid(unittest.TestCase):
    def test_no_free_inference_from_missing_points(self):
        g = ObstacleGrid()
        g.landmarks([], 0.0)
        self.assertTrue((g.data() == -1).all())

    def test_tof_arc_never_clears_cone(self):
        g = ObstacleGrid()
        g.range_arc(0, 0, 0, 1.0, 0.35)
        self.assertGreater(np.sum(g.data() == 100), 0)
        self.assertEqual(np.sum(g.data() == 0), 0)
        before = g.data().copy()
        g.range_arc(0, 0, 0, float("inf"), 0.35)
        np.testing.assert_array_equal(before, g.data())

    def test_floor_isolated_and_high_points_rejected(self):
        g = ObstacleGrid()
        g.landmarks(
            [[1, 0, 0.2], [1.01, 0, 0.2], [1.02, 0, 0.2], [2, 0, 0.2], [0, 0, 0.01], [0, 0, 2]], 0
        )
        self.assertGreater(np.sum(g.visual), 0)
        self.assertFalse(g.visual[200, 240])
        g.landmarks([], 0)
        self.assertFalse(g.visual.any())

    def test_obstacle_overrides_traversed_footprint(self):
        g = ObstacleGrid()
        g.footprint(0, 0, 0)
        self.assertGreater(np.sum(g.free), 0)
        self.assertEqual(g.data()[0, 0], -1)
        g.range_arc(0, 0, 0, 0.1, 0.35)
        self.assertTrue((g.data()[g.tof] == 100).all())


if __name__ == "__main__":
    unittest.main()

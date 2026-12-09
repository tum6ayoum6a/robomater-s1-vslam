"""Synthetic geometry checks for the optional radius filter and cloud layout."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from landmark_filter import select_landmarks


class FilterTests(unittest.TestCase):
    def cloud(self, rows):
        return np.array(
            rows, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("observations", "<u4")]
        )

    def test_confidence_and_invalid_coordinates(self):
        points = self.cloud(
            [(0, 0, 0, 2), (1, 0, 0, 3), (float("nan"), 0, 0, 4), (float("inf"), 0, 0, 5)]
        )
        self.assertEqual(select_landmarks(points).tolist(), [False, True, False, False])

    def test_radius_keeps_cluster_and_rejects_isolated_point(self):
        points = self.cloud([(0, 0, 0, 3), (0.01, 0, 0, 3), (0, 0.01, 0, 3), (10, 0, 0, 4)])
        self.assertEqual(
            select_landmarks(points, radius=0.1, min_neighbors=2).tolist(),
            [True, True, True, False],
        )
        self.assertEqual(select_landmarks(points).tolist(), [True] * 4)

    def test_unreliable_points_do_not_support_neighbors(self):
        points = self.cloud([(0, 0, 0, 3), (0.01, 0, 0, 1), (0, 0.01, 0, 1)])
        self.assertFalse(select_landmarks(points, radius=0.1, min_neighbors=1).any())

    def test_empty_snapshot(self):
        self.assertEqual(len(select_landmarks(self.cloud([]), radius=0.1)), 0)


if __name__ == "__main__":
    unittest.main()

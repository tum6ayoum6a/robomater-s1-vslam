import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from floor_geometry import (
    fit_inverse_depth,
    floor_mask,
    floor_plane_depth,
    obstruction_mask,
    projected_floor_cells,
    visible_floor_landmarks,
)
from metric_filter import select_metric
from obstacle_grid import ObstacleGrid


class TestCameraMapping(unittest.TestCase):
    def test_floor_anchor_denoising_preserves_image_ray(self):
        transform = np.eye(4)
        transform[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        transform[2, 3] = 0.35
        original = np.array([[0.1, 0.31, 1.5], [-0.2, 0.39, 2.0]])
        denoised = floor_plane_depth(original, transform, 0.0)
        np.testing.assert_allclose(
            denoised[:, :2] / denoised[:, 2:3], original[:, :2] / original[:, 2:3]
        )
        world = denoised @ transform[:3, :3].T + transform[:3, 3]
        np.testing.assert_allclose(world[:, 2], 0.0, atol=1e-8)

    def test_occluding_surface_excludes_floor_anchor(self):
        k = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
        # Both points project into the same patch. The far one is on the floor.
        points = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 1.0]])
        visible = visible_floor_landmarks(points, np.eye(4), k, (100, 100), 2.0)
        self.assertEqual(len(visible), 0)
        visible = visible_floor_landmarks(points[:1], np.eye(4), k, (100, 100), 2.0)
        self.assertEqual(len(visible), 1)

    def test_independent_views_and_obstacle_priority(self):
        grid = ObstacleGrid(size=4)
        y, x = np.array([30]), np.array([35])
        grid.camera_observation(y, x, np.array([True]), np.array([0.0, 0.0]))
        for _ in range(10):
            grid.camera_observation(y, x, np.array([True]), np.array([0.0, 0.0]))
        self.assertEqual(grid.data()[30, 35], -1)
        grid.camera_observation(y, x, np.array([True]), np.array([0.06, 0.0]))
        self.assertEqual(grid.data()[30, 35], 0)
        grid.tof[30, 35] = True
        self.assertEqual(grid.data()[30, 35], 100)
        grid.tof[30, 35] = False
        grid.camera_observation(y, x, np.array([False]), np.array([0.06, 0.0]))
        self.assertEqual(grid.data()[30, 35], 0)  # uncertainty does not erase a measured floor
        grid.camera_observation(
            y, x, np.array([False]), np.array([0.06, 0.0]), blocked=np.array([True])
        )
        self.assertEqual(grid.data()[30, 35], -1)

    def test_three_observations_and_spatial_support(self):
        xyz = np.array(
            [[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0], [0, 0, 0.02], [2, 2, 2], [0.01, 0.01, 0.01]]
        )
        np.testing.assert_array_equal(select_metric(xyz, [3, 3, 3, 3, 3, 2]), [1, 1, 1, 1, 0, 0])

    def test_depth_fit_recovers_affine_inverse_depth_with_outliers(self):
        h, w = 160, 240
        k = np.array([[180.0, 0, 120], [0, 180.0, 80], [0, 0, 1]])
        v, u = np.mgrid[15:150:12, 15:230:12]
        z = 1 + u / 80 + v / 150
        q = (1 / z - 0.12) / 0.7
        image = np.zeros((h, w), np.float32)
        image[v, u] = q
        points = np.column_stack(
            [(u.ravel() - 120) / 180 * z.ravel(), (v.ravel() - 80) / 180 * z.ravel(), z.ravel()]
        )
        points[::9] *= 1.7
        fit = fit_inverse_depth(image, points, k)
        self.assertAlmostEqual(fit["a"], 0.7, places=5)
        self.assertAlmostEqual(fit["b"], 0.12, places=5)
        self.assertGreater(fit["inliers"], 100)
        with self.assertRaises(ValueError):
            fit_inverse_depth(np.ones_like(image), points, k)

    def test_floor_projection_does_not_clear_wall_or_barrel(self):
        h, w = 240, 320
        k = np.array([[240.0, 0, 160], [0, 240.0, 120], [0, 0, 1]])
        # Optical x right, y down, z forward. Camera 35 cm above horizontal floor.
        transform = np.eye(4)
        transform[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        transform[2, 3] = 0.35
        v, u = np.mgrid[:h, :w]
        inv = np.maximum((v - 120) / 240 / 0.35, 0.001)
        exclusion = np.ones((h, w), np.uint8) * 255
        exclusion[200:, 140:180] = 0
        mask = floor_mask(inv, {"a": 1.0, "b": 0.0}, k, transform, 0, exclusion)
        self.assertGreater(mask.sum(), 1000)
        self.assertFalse(mask[:120].any())
        self.assertFalse(mask[200:, 140:180].any())
        grid = ObstacleGrid(size=6)
        yy, xx, free, blocked = projected_floor_cells(grid, mask, k, transform, 0, [0, 0])
        self.assertFalse(blocked.any())
        self.assertGreater(free.sum(), 30)
        self.assertTrue((grid.x[yy[free], xx[free]] > 0).all())
        self.assertFalse((grid.data() == 0).any())
        # Self-occlusion is absence of evidence, not a negative floor vote.
        yy, xx, free, blocked = projected_floor_cells(
            grid, mask, k, transform, 0, [0, 0], visibility_mask=np.zeros_like(mask)
        )
        self.assertEqual(len(yy), 0)

    def test_only_positive_foreground_obstruction_revokes_floor(self):
        h, w = 240, 320
        k = np.array([[240.0, 0, 160], [0, 240.0, 120], [0, 0, 1]])
        transform = np.eye(4)
        transform[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        transform[2, 3] = 0.35
        v, u = np.mgrid[:h, :w]
        relative = np.maximum((v - 120) / 240 / 0.35, 0.001)
        fit = {"a": 1.0, "b": 0.0}
        self.assertFalse(obstruction_mask(relative, fit, k, transform, 0.0).any())
        relative[160:200, 80:120] = 2.5  # an elevated foreground object, depth 40 cm
        obstructed = obstruction_mask(relative, fit, k, transform, 0.0)
        self.assertTrue(obstructed[160:200, 80:120].all())
        exclusion = np.ones((h, w), np.uint8)
        exclusion[160:200, 80:120] = 0
        self.assertFalse(obstruction_mask(relative, fit, k, transform, 0.0, exclusion).any())


if __name__ == "__main__":
    unittest.main()

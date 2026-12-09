import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from similarity import fit_similarity


class FitTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.source = rng.normal(size=(60, 3))
        self.rotation = Rotation.from_euler("xyz", [0.08, -0.12, 0.7]).as_matrix()
        self.target = 2.4 * self.source @ self.rotation.T + [3, -2, 0.4]

    def test_scale_rotation_translation_with_outliers(self):
        target = self.target.copy()
        target[:5] += [1, -1, 3]
        scale, rotation, translation, rmse, inliers = fit_similarity(self.source, target)
        self.assertAlmostEqual(scale, 2.4, places=5)
        np.testing.assert_allclose(rotation, self.rotation, atol=1e-6)
        np.testing.assert_allclose(translation, [3, -2, 0.4], atol=1e-6)
        self.assertLess(rmse, 1e-5)
        self.assertEqual(inliers, 55)

    def test_planar_trajectory(self):
        source = self.source.copy()
        source[:, 2] = 0
        target = 1.7 * source @ self.rotation.T + [1, 2, 0]
        self.assertAlmostEqual(fit_similarity(source, target)[0], 1.7, places=6)

    def test_straight_or_stationary_is_rejected(self):
        source = np.zeros((20, 3))
        source[:, 0] = np.arange(20) * 0.1
        with self.assertRaises(ValueError):
            fit_similarity(source, source)
        with self.assertRaises(ValueError):
            fit_similarity(np.zeros((20, 3)), self.target[:20])

    def test_nearly_straight_early_calibration_is_rejected(self):
        target = np.zeros((25, 3))
        target[:, 0] = np.linspace(0, 0.8, 25)
        target[-5:, 1] = np.linspace(0, 0.04, 5)
        with self.assertRaises(ValueError):
            fit_similarity(target * 2, target)

    def test_invalid_and_short_data(self):
        with self.assertRaises(ValueError):
            fit_similarity(self.source[:8], self.target[:8])
        bad = self.source.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_similarity(bad, self.target)


if __name__ == "__main__":
    unittest.main()

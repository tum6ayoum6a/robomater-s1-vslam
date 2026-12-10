import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from map_anchors import MapAnchors, visual_camera_prior


class TestMapAnchors(unittest.TestCase):
    def test_persistent_anchor_recovery_and_pose_prior(self):
        rng = np.random.default_rng(11)
        raw = rng.uniform(-1, 1, (100, 3))
        rotation = Rotation.from_euler("z", 0.2).as_matrix()
        translation = np.array([0.3, -0.1, 0.2])
        solution = (1.7, rotation, translation, 0, 100)
        target = 1.7 * raw @ rotation.T + translation
        anchors = MapAnchors()
        self.assertTrue(anchors.reference(np.arange(100), target, np.full(100, 3)))
        shifted = raw + np.array([0.3, -0.2, 0])
        recovered = anchors.propose(np.arange(100), shifted, np.full(100, 3), solution)
        self.assertIsNotNone(recovered)
        s, r, t, *_ = recovered
        np.testing.assert_allclose(s * shifted @ r.T + t, target, atol=1e-7)
        distorted = shifted + rng.normal(0, 0.15, shifted.shape)
        self.assertIsNone(anchors.propose(np.arange(100), distorted, np.full(100, 3), solution))
        local = np.eye(4)
        local[:3, 3] = [0.4, 0.5, 0]
        prior = visual_camera_prior(solution, np.eye(4), local, np.eye(4))
        np.testing.assert_allclose(1.7 * rotation @ prior[:3, 3] + translation, local[:3, 3])


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from metric_alignment import visual_innovation


class TestInnovation(unittest.TestCase):
    def test_gradual_accumulated_drift_is_not_a_jump(self):
        local = np.eye(4)
        local[:2, 3] = [8, 3]
        correction = np.eye(4)
        correction[:3, :3] = Rotation.from_euler("z", 0.8).as_matrix()
        correction[:2, 3] = [1.2, 0.3]
        metric = correction @ local
        metric[0, 3] += 0.02
        distance, yaw = visual_innovation(metric, local, correction)
        self.assertAlmostEqual(distance, 0.02)
        self.assertLess(yaw, 1e-6)

    def test_sudden_jump_is_detected(self):
        local = np.eye(4)
        correction = np.eye(4)
        correction[0, 3] = 1.2
        metric = correction @ local
        metric[0, 3] += 1.0
        distance, yaw = visual_innovation(metric, local, correction)
        self.assertGreater(distance, 0.75)
        metric[:3, :3] = Rotation.from_euler("z", 0.7).as_matrix()
        self.assertGreater(visual_innovation(metric, local, correction)[1], 0.5)


if __name__ == "__main__":
    unittest.main()

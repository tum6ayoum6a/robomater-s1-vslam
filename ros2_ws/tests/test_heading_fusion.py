import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from heading_fusion import HeadingFusion, wrap


class TestHeadingFusion(unittest.TestCase):
    def test_lateral_visual_yaw_error_is_suppressed(self):
        fusion = HeadingFusion()
        fusion.update(0.0, 0.0, 0.0)
        for i in range(1, 101):
            yaw, accepted, _ = fusion.update(math.radians(5), 0.0, i * 0.1)
            self.assertTrue(accepted)
        self.assertLess(abs(yaw), math.radians(1.5))

    def test_real_turn_tracks_gyro_immediately(self):
        fusion = HeadingFusion()
        fusion.update(0.3, 0.0, 0.0)
        for i in range(1, 101):
            heading = i * 0.01
            yaw, accepted, _ = fusion.update(wrap(0.3 + heading), heading, i * 0.1)
            self.assertTrue(accepted)
            self.assertAlmostEqual(wrap(yaw - heading), 0.3)

    def test_jump_is_rejected_without_rotating_correction(self):
        fusion = HeadingFusion()
        fusion.update(0.0, 0.0, 0.0)
        yaw, accepted, error = fusion.update(0.5, 0.0, 0.1)
        self.assertFalse(accepted)
        self.assertEqual(yaw, 0.0)
        self.assertEqual(fusion.offset, 0.0)
        self.assertAlmostEqual(error, 0.5)

    def test_slow_gyro_drift_is_corrected_and_angles_wrap(self):
        fusion = HeadingFusion()
        fusion.update(3.12, 3.12, 0.0)
        for i in range(1, 601):
            yaw, accepted, _ = fusion.update(3.12, wrap(3.12 + i * 0.0001), i * 0.1)
            self.assertTrue(accepted)
        self.assertLess(abs(wrap(yaw - 3.12)), 0.06)
        self.assertLess(fusion.offset, 0.0)


if __name__ == "__main__":
    unittest.main()

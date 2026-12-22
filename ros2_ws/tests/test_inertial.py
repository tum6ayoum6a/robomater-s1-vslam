import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from inertial import Inertial


class TestInertial(unittest.TestCase):
    def calibrated(self, gravity=(0, 0, 9.80665), bias=(0, 0, 0.012)):
        f = Inertial()
        for i in range(61):
            f.update(gravity, bias, i * 0.01, True)
        self.assertTrue(f.ready)
        return f

    def test_gravity_and_gyro_bias(self):
        f = self.calibrated()
        a, w = f.update([0, 0, 9.80665], [0, 0, 0.012], 0.61, True)
        np.testing.assert_allclose(a, 0, atol=1e-9)
        np.testing.assert_allclose(w, 0, atol=1e-9)

    def test_acceleration_not_mistaken_for_tilt(self):
        f = self.calibrated()
        for i in range(61, 261):
            a, _ = f.update([0.5, -0.3, 9.80665], [0, 0, 0.012], i * 0.01, False)
        np.testing.assert_allclose(a, [0.5, -0.3, 0], atol=1e-9)

    def test_tilt_gyro_propagation(self):
        f = self.calibrated(bias=(0, 0, 0))
        for i in range(61, 161):
            angle = (i - 60) * 0.001
            gravity = Rotation.from_rotvec([-angle, 0, 0]).apply([0, 0, 9.80665])
            a, _ = f.update(gravity, [0.1, 0, 0], i * 0.01, False)
        np.testing.assert_allclose(a, 0, atol=1e-8)

    def test_no_calibration_in_motion_and_rewind(self):
        f = Inertial()
        for i in range(100):
            self.assertIsNone(f.update([0, 0, 9.80665], [0, 0, 0.2], i * 0.01, False))
        self.assertFalse(f.ready)
        self.assertIsNone(f.update([0, 0, 9.8], [0, 0, 0], 0.5, True))

    def test_slow_turn_during_stale_wheel_stop_does_not_relearn_bias(self):
        f = self.calibrated(bias=(0, 0, 0))
        # A long measured stop, then IMU sees the turn before 30Hz wheel telemetry.
        for i in range(61, 261):
            f.update([0, 0, 9.80665], [0, 0, 0], i * 0.01, True)
        for i in range(261, 265):
            _, w = f.update([0, 0, 9.80665], [0, 0, 0.055], i * 0.01, True)
            self.assertAlmostEqual(w[2], 0.055)
        np.testing.assert_allclose(f.bias, 0, atol=1e-12)

    def test_gap_requires_calibration(self):
        f = self.calibrated()
        self.assertIsNone(f.update([0, 0, 9.8], [0, 0, 0], 1.0, False))
        self.assertFalse(f.ready)

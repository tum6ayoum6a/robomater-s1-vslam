import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from wheel_slip import WheelSlipMonitor


class TestWheelSlip(unittest.TestCase):
    def feed(self, monitor, start, count, wheel=0.0, gyro=0.2, vx=0.06):
        for i in range(count):
            t = start + i * 0.034
            monitor.update(t, vx, 0.0, wheel, t, gyro)

    def test_real_turn_is_not_slip_when_both_agree(self):
        m = WheelSlipMonitor()
        self.feed(m, 0, 100, wheel=0.4, gyro=0.4)
        self.assertFalse(m.slipping)

    def test_brief_disagreement_does_not_latch(self):
        m = WheelSlipMonitor()
        self.feed(m, 0, 3)
        self.feed(m, 0.11, 10, gyro=0.0)
        self.assertFalse(m.slipping)

    def test_slip_latches_until_measured_stop(self):
        m = WheelSlipMonitor()
        self.feed(m, 0, 10)
        self.assertTrue(m.slipping)
        self.feed(m, 0.4, 50, gyro=0.0)  # Wheel rotation persisting after body stopped.
        self.assertTrue(m.slipping)
        self.feed(m, 2.2, 20, gyro=0.0, vx=0.0)
        self.assertFalse(m.slipping)
        self.assertEqual(m.events, 1)

    def test_stale_or_nonfinite_gyro_cannot_confirm_slip(self):
        m = WheelSlipMonitor()
        for i in range(50):
            t = i * 0.034
            m.update(t, 0.1, 0, 0, t - 0.1, 0.5)
        self.assertFalse(m.slipping)
        m.update(2, 0.1, 0, 0, 2, math.nan)
        self.assertFalse(m.slipping)

    def test_gap_cannot_confirm_a_continuous_disagreement(self):
        m = WheelSlipMonitor()
        self.feed(m, 0, 3)
        m.update(1.0, 0.06, 0.0, 0.0, 1.0, 0.2)
        self.assertFalse(m.slipping)

    def test_time_reset_does_not_preserve_a_future_fault(self):
        m = WheelSlipMonitor()
        self.feed(m, 10, 10)
        self.assertTrue(m.slipping)
        m.update(0, 0, 0, 0, 0, 0)
        self.assertFalse(m.slipping)

    def test_straight_slip_is_not_claimed_observable(self):
        m = WheelSlipMonitor()
        self.feed(m, 0, 100, gyro=0)
        self.assertFalse(m.slipping)


if __name__ == "__main__":
    unittest.main()

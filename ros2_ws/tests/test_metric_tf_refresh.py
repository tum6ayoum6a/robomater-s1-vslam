import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

from geometry_msgs.msg import TransformStamped
from rclpy.clock import ClockType
from rclpy.time import Time
from tf2_ros import Buffer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from metric_alignment import Alignment


class TestTransformRefresh(unittest.TestCase):
    def make_alignment(self):
        node = Alignment.__new__(Alignment)
        node.map_stability = NS(ready=True)
        node.quality = NS(ready=True)
        node.historical_path_safe = True
        node.solution = (1.0,)
        node.reason = "Aligned; scale frozen until explicit reset"
        node.tracking = {"state": "Tracking", "pose_valid": True}
        node.last_accepted_wall = time.monotonic()
        node.last_accepted_ros = 847.0
        node.tf_tolerance = 0.3
        node.last_correction = TransformStamped()
        node.last_correction.header.frame_id = "map"
        node.last_correction.child_frame_id = "odom"
        node.last_correction.transform.rotation.w = 1.0
        self.clock = NS(seconds=847.13)
        node.get_clock = lambda: NS(
            now=lambda: Time(seconds=self.clock.seconds, clock_type=ClockType.ROS_TIME)
        )
        node.broadcaster = Mock()
        return node

    def test_reported_future_extrapolation_is_covered(self):
        node = self.make_alignment()
        buffer = Buffer()
        previous = TransformStamped()
        previous.header.frame_id, previous.child_frame_id = "map", "odom"
        previous.header.stamp = Time(seconds=847.08).to_msg()
        previous.transform.rotation.w = 1.0
        buffer.set_transform(previous, "previous")
        node.broadcaster.sendTransform.side_effect = lambda tf: buffer.set_transform(tf, "refresh")
        node.refresh_transform()
        # Exact requested/latest timestamps from the user log. This uses real tf2,
        # not a mock returning success regardless of temporal coverage.
        result = buffer.lookup_transform("odom", "map", Time(seconds=847.13))
        self.assertAlmostEqual(result.transform.rotation.w, 1.0)
        stamp = Time.from_msg(node.last_correction.header.stamp).nanoseconds * 1e-9
        self.assertAlmostEqual(stamp, 847.43)

    def test_periodic_refresh_does_not_need_new_camera_callback(self):
        node = self.make_alignment()
        for seconds in (847.13, 847.2, 847.4):
            self.clock.seconds = seconds
            node.refresh_transform()
            stamp = Time.from_msg(node.last_correction.header.stamp).nanoseconds * 1e-9
            self.assertAlmostEqual(stamp, seconds + 0.3)
        self.assertEqual(node.broadcaster.sendTransform.call_count, 3)

    def test_stale_rejected_lost_and_reset_stop_refresh(self):
        for change in ("wall", "ros", "lost", "rejected", "reset", "clock_reset"):
            node = self.make_alignment()
            if change == "wall":
                node.last_accepted_wall -= 3.0
            if change == "ros":
                self.clock.seconds = 847.6
            if change == "lost":
                node.tracking["state"] = "Lost"
            if change == "rejected":
                node.reason = "Visual heading disagreement"
            if change == "reset":
                node.last_correction = None
            if change == "clock_reset":
                self.clock.seconds = 1.0
            node.refresh_transform()
            self.assertFalse(node.navigation_usable(), change)
            node.broadcaster.sendTransform.assert_not_called()


if __name__ == "__main__":
    unittest.main()

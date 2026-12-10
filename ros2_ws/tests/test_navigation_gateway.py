import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

from geometry_msgs.msg import TransformStamped
from rclpy.action import GoalResponse
from rclpy.clock import ClockType
from rclpy.time import Time
from tf2_ros import Buffer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from navigation_gateway import Gateway


class TestGateway(unittest.TestCase):
    def make(self):
        node = Gateway.__new__(Gateway)
        node.localization = {"usable": True}
        node.status_wall = time.monotonic()
        node.busy = False
        node.announce = Mock()
        node.client = NS(server_is_ready=lambda: True)
        node.get_clock = lambda: NS(now=lambda: Time(seconds=209.1, clock_type=ClockType.ROS_TIME))
        tf = TransformStamped()
        tf.header.stamp = Time(seconds=209.1).to_msg()
        node.buffer = NS(lookup_transform=lambda *args: tf)
        return node

    def test_fresh_goal_accepted_and_concurrent_goal_rejected(self):
        node = self.make()
        self.assertEqual(node.accept(None), GoalResponse.ACCEPT)
        self.assertEqual(node.accept(None), GoalResponse.REJECT)

    def test_lost_status_rejects_before_tf_lookup(self):
        node = self.make()
        node.localization = {"usable": False, "reason": "Visual disagreement >0.75 m"}
        node.buffer.lookup_transform = Mock(side_effect=AssertionError("must not query stale TF"))
        self.assertEqual(node.accept(None), GoalResponse.REJECT)
        node.buffer.lookup_transform.assert_not_called()

    def test_disjoint_tf_history_from_screenshot_is_rejected(self):
        node = self.make()
        node.buffer = Buffer()
        for parent, child, seconds in [
            ("map", "odom", 142.644),
            ("odom", "base_link", 199.1),
            ("odom", "base_link", 209.1),
        ]:
            tf = TransformStamped()
            tf.header.frame_id = parent
            tf.child_frame_id = child
            tf.header.stamp = Time(seconds=seconds).to_msg()
            tf.transform.rotation.w = 1.0
            node.buffer.set_transform(tf, "test")
        self.assertEqual(node.accept(None), GoalResponse.REJECT)

    def test_lost_tracking_cancels_active_goal_once(self):
        node = self.make()
        node.active = NS(is_cancel_requested=False)
        node.downstream = Mock()
        node.cancel_sent = False
        node.interrupted = False
        node.localization = {"usable": False, "reason": "Lost"}
        node.monitor()
        node.monitor()
        node.downstream.cancel_goal_async.assert_called_once()
        self.assertTrue(node.interrupted)

    def test_short_frame_gap_holds_action_but_long_gap_cancels(self):
        node = self.make()
        node.active = NS(is_cancel_requested=False)
        node.downstream = Mock()
        node.cancel_sent = False
        node.localization = {
            "usable": False,
            "reason": "Aligned; scale frozen",
            "accepted_visual_age_ros_s": 0.7,
            "visual_received_age_wall_s": 0.8,
            "stella": {"state": "Tracking", "pose_valid": True},
            "map_stability": {"ready": True},
        }
        # New goals remain rejected during the gap; no freshness is fabricated.
        self.assertEqual(node.accept(None), GoalResponse.REJECT)
        node.monitor()
        node.downstream.cancel_goal_async.assert_not_called()
        node.gap_started -= 1.1
        node.monitor()
        node.downstream.cancel_goal_async.assert_called_once()

    def test_rejected_pose_never_gets_frame_gap_grace(self):
        node = self.make()
        node.active = NS(is_cancel_requested=False)
        node.downstream = Mock()
        node.cancel_sent = False
        node.localization = {
            "usable": False,
            "reason": "Visual jump >0.75 m",
            "accepted_visual_age_ros_s": 0.7,
            "visual_received_age_wall_s": 0.8,
            "stella": {"state": "Tracking", "pose_valid": True},
            "map_stability": {"ready": True},
        }
        node.monitor()
        node.downstream.cancel_goal_async.assert_called_once()


if __name__ == "__main__":
    unittest.main()

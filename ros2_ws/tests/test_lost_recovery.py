"""The recovery timer must work without incoming visual poses."""

import importlib.util
import sys
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
ROS = importlib.util.find_spec("rclpy") is not None
if ROS:
    from geometry_msgs.msg import TransformStamped
    from metric_alignment import Alignment
    from nav_msgs.msg import Odometry


@unittest.skipUnless(ROS, "ROS environment required")
class TestLostRecovery(unittest.TestCase):
    def node(self):
        node = Alignment.__new__(Alignment)
        node.solution = (1, None, None)
        node.tracking = {"state": "Lost"}
        odom = Odometry()
        odom.header.stamp.sec = 2
        odom.pose.pose.orientation.w = 1.0
        node.odom = deque([(2.0, odom)])
        node.imu = deque([(2.0, None)])
        node.centered = Mock(return_value=True)
        transform = TransformStamped()
        transform.transform.rotation.w = 1.0
        node.buffer = SimpleNamespace(lookup_transform=Mock(return_value=transform))
        node.get_clock = Mock(
            return_value=SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=2_050_000_000))
        )
        node.maybe_relocalize = Mock()
        return node

    def test_lost_without_pose_requests_prior(self):
        node = self.node()
        node.recover_lost()
        self.assertEqual(node.maybe_relocalize.call_count, 1)
        self.assertTrue(node.maybe_relocalize.call_args.kwargs["lost"])

    def test_stale_odometry_and_tracking_do_not_request(self):
        node = self.node()
        node.get_clock = Mock(
            return_value=SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=3_000_000_000))
        )
        node.recover_lost()
        node.maybe_relocalize.assert_not_called()
        node = self.node()
        node.tracking["state"] = "Tracking"
        node.recover_lost()
        node.maybe_relocalize.assert_not_called()

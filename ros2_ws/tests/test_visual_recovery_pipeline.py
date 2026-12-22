"""Drive the actual alignment callback with ROS messages, without DDS or a robot."""

import json
import math
import sys
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.clock import ClockType
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from heading_fusion import HeadingFusion
from metric_alignment import Alignment
from visual_quality import RecoveryConsensus, VisualQuality


class TestVisualRecoveryPipeline(unittest.TestCase):
    def setUp(self):
        n = Alignment.__new__(Alignment)
        self.node = n
        self.now = 0.0
        n.solution = (1.0, np.eye(3), np.zeros(3), 0.0, 100)
        n.quality = VisualQuality()
        n.recovery_consensus = RecoveryConsensus()
        n.map_stability = NS(ready=True)
        n.tracking_frames = deque(maxlen=50)
        n.pending_visual = None
        n.tracking = dict(state="Tracking", pose_valid=True)
        n.odom = deque(maxlen=500)
        n.imu = deque(maxlen=500)
        n.heading_enabled = True
        n.heading_parameters = dict(
            time_constant=60.0,
            max_correction_rate=math.radians(0.05),
            max_innovation=math.radians(8),
        )
        n.heading_filter = HeadingFusion(**n.heading_parameters)
        n.heading_diagnostics = {}
        n.normal_translation_limit = 0.25
        n.normal_yaw_limit = math.radians(3)
        n.last_correction_matrix = np.eye(4)
        n.last_correction = TransformStamped()
        n.last_accepted_ros = 0.0
        n.last_accepted_wall = time.monotonic()
        n.reason = "Aligned; test"
        n.last_received_visual_ros = None
        n.last_received_visual_wall = 0.0
        n.last_visual_wall = 0.0
        n.visual_count = 0
        n.first_fault = None
        n.rejected_poses = 0
        n.relocalization_requests = 0
        n.accepted_landmark_ids = set()
        n.accepted_pose_times = set()
        n.historical_path_safe = True
        n.native_recovered_stamp = None
        n.recovery_generation = 0
        n.wheel_slip_events = 0
        n.accepted_wheel_slip_events = 0
        n.wheel_slipping = False
        n.tf_tolerance = 0.5
        n.centered = lambda t: True
        transform = TransformStamped()
        transform.transform.rotation.w = 1.0
        n.buffer = NS(lookup_transform=lambda *a: transform)
        n.get_clock = lambda: NS(
            now=lambda: Time(seconds=self.now + 0.02, clock_type=ClockType.ROS_TIME)
        )
        n.raw_pose_pub = Mock()
        n.validated_raw_pose_pub = Mock()
        n.pose_pub = Mock()
        n.broadcaster = Mock()
        n.report = Mock()
        n.maybe_relocalize = Mock()
        n.optimized_agreement = Mock(return_value=True)
        n.map_anchors = NS(
            ids=np.arange(100), diagnostics=dict(state="anchors consistent", common_ids=100)
        )
        self.feed(0.0)
        self.feed(0.1)
        self.feed(0.2)
        self.assertEqual(n.validated_raw_pose_pub.publish.call_count, 1)

    def feed(self, t, x=0.0, heading=0.0):
        self.now = t
        n = self.node
        d = dict(
            stamp_ros_s=t,
            state="Tracking",
            pose_valid=True,
            matched_landmarks=60,
            reprojection_inliers=50,
            tracked_grid_cells=6,
            reprojection_median_px=0.8,
            tracked_landmark_ids=list(range(50)),
        )
        n.tracking = d
        n.tracking_frames.append(d)
        local = Odometry()
        local.header.stamp.sec = int(t)
        local.header.stamp.nanosec = round((t - int(t)) * 1e9)
        local.pose.pose.orientation.w = 1.0
        n.odom.append((t, local))
        n.imu.append((t, 0.0))
        visual = Odometry()
        visual.header.stamp = local.header.stamp
        visual.pose.pose.position.x = x
        q = Rotation.from_euler("z", heading).as_quat()
        (
            visual.pose.pose.orientation.x,
            visual.pose.pose.orientation.y,
            visual.pose.pose.orientation.z,
            visual.pose.pose.orientation.w,
        ) = map(float, q)
        n.visual(visual)

    def test_bad_frame_never_reaches_mapper_or_changes_heading(self):
        n = self.node
        count = n.validated_raw_pose_pub.publish.call_count
        offset = n.heading_filter.offset
        self.feed(0.3, heading=math.pi / 2)
        self.assertEqual(n.validated_raw_pose_pub.publish.call_count, count)
        self.assertEqual(n.heading_filter.offset, offset)
        self.assertFalse(n.navigation_usable())
        for t in [0.4, 0.5, 0.6]:
            self.feed(t)
        self.assertTrue(n.navigation_usable())
        self.assertEqual(n.validated_raw_pose_pub.publish.call_count, count + 1)

    def test_wheel_fault_keeps_evidence_until_verified_translation_recovery(self):
        n = self.node
        n.on_wheels(String(data=json.dumps(dict(events=1, slipping=True))))
        self.feed(0.3, x=0.8)
        self.assertEqual(n.accepted_wheel_slip_events, 0)
        self.assertFalse(n.navigation_usable())
        n.on_wheels(String(data=json.dumps(dict(events=1, slipping=False))))
        for i in range(22):
            self.feed(0.4 + i * 0.1, x=0.8)
        self.assertTrue(n.navigation_usable())
        self.assertAlmostEqual(n.last_correction_matrix[0, 3], 0.8)
        self.assertEqual(n.accepted_wheel_slip_events, 1)

    def test_smooth_ninety_degree_pose_cannot_be_accepted_as_relocalization(self):
        n = self.node
        count = n.validated_raw_pose_pub.publish.call_count
        n.quality.reset()
        n.native_recovered_stamp = 0.3
        for i in range(30):
            self.feed(0.3 + i * 0.1, x=0.8, heading=math.pi / 2)
        self.assertFalse(n.navigation_usable())
        self.assertEqual(n.validated_raw_pose_pub.publish.call_count, count)
        self.assertAlmostEqual(n.last_correction_matrix[0, 3], 0.0)


if __name__ == "__main__":
    unittest.main()

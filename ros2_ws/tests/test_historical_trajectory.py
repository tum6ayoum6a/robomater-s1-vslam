import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as Trajectory
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from metric_alignment import Alignment


class TestHistoricalTrajectory(unittest.TestCase):
    def make(self):
        node = Alignment.__new__(Alignment)
        node.solution = (1.0, np.eye(3), np.zeros(3), 0.0, 100)
        node.map_stability = NS(ready=True)
        node.map_epoch_stamp = 0.0
        node.map_epoch = 0
        node.last_trajectory_attempt = None
        node.trajectory_cache = {}
        node.accepted_pose_times = {1.0, 3.0}
        node.history_reference_poses = {}
        node.historical_path_safe = True
        node.map_trajectory_stamp = None
        node.path_diagnostics = {}
        node.trajectory_pub = Mock()
        node.report = Mock()
        node.optimized_trajectory = self.path()
        return node

    def path(self, move=0.0, turn=0.0, stamp=4):
        result = Trajectory()
        result.header.stamp.sec = stamp
        for t in [1, 2, 3]:
            pose = PoseStamped()
            pose.header.stamp.sec = t
            pose.pose.position.x = float(t + move)
            q = Rotation.from_euler("z", turn if t != 2 else math.pi / 2).as_quat()
            (
                pose.pose.orientation.x,
                pose.pose.orientation.y,
                pose.pose.orientation.z,
                pose.pose.orientation.w,
            ) = map(float, q)
            result.poses.append(pose)
        return result

    def test_only_previously_accepted_frames_anchor_the_map(self):
        node = self.make()
        node.publish_optimized_trajectory()
        output = node.trajectory_pub.publish.call_args.args[0]
        self.assertEqual([p.header.stamp.sec for p in output.poses], [1, 3])
        self.assertEqual(output.header.frame_id, "map")
        self.assertEqual(set(node.history_reference_poses), {1.0, 3.0})

    def test_refinement_replaces_positions_but_retains_original_safety_reference(self):
        node = self.make()
        node.publish_optimized_trajectory()
        node.optimized_trajectory = self.path(move=0.1, turn=0.02, stamp=5)
        node.publish_optimized_trajectory()
        self.assertTrue(node.historical_path_safe)
        self.assertAlmostEqual(
            node.trajectory_pub.publish.call_args.args[0].poses[0].pose.position.x, 1.1
        )
        self.assertAlmostEqual(node.history_reference_poses[1.0][0, 3], 1.0)

    def test_bad_historical_flip_is_held_until_a_valid_refinement_returns(self):
        node = self.make()
        node.publish_optimized_trajectory()
        node.optimized_trajectory = self.path(turn=math.pi / 2, stamp=5)
        node.publish_optimized_trajectory()
        self.assertFalse(node.historical_path_safe)
        self.assertIsNone(node.map_trajectory_stamp)
        self.assertEqual(node.trajectory_pub.publish.call_count, 1)
        node.optimized_trajectory = self.path(turn=0.01, stamp=6)
        node.publish_optimized_trajectory()
        self.assertTrue(node.historical_path_safe)
        self.assertEqual(node.trajectory_pub.publish.call_count, 2)

    def test_invalid_historical_orientation_does_not_replace_a_valid_snapshot(self):
        node = self.make()
        node.publish_optimized_trajectory()
        node.optimized_trajectory = self.path(stamp=5)
        node.optimized_trajectory.poses[0].pose.orientation.w = 0.0
        node.publish_optimized_trajectory()
        self.assertFalse(node.historical_path_safe)
        self.assertEqual(node.trajectory_pub.publish.call_count, 1)

    def test_trajectory_older_than_revision_is_not_published(self):
        node = self.make()
        node.map_epoch_stamp = 5.0
        node.publish_optimized_trajectory()
        node.trajectory_pub.publish.assert_not_called()


if __name__ == "__main__":
    unittest.main()

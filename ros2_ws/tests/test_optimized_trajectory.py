import sys
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as Trajectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from metric_alignment import Alignment


class TestOptimizedCalibration(unittest.TestCase):
    def test_updated_trajectory_replaces_old_sources_with_same_measured_targets(self):
        state = NS(solution=None, pairs=deque([(np.zeros(3), np.zeros(3))]), calibration_targets={})
        trajectory = Trajectory()
        trajectory.header.stamp.sec = 30
        for i in range(25):
            pose = PoseStamped()
            pose.header.stamp.sec = i + 1
            pose.pose.position.x = float(i * 0.05 + 0.3)
            pose.pose.orientation.w = 1.0
            trajectory.poses.append(pose)
            state.calibration_targets[float(i + 1)] = np.array([i * 0.05, 0.0, 0.2])
        Alignment.on_trajectory(state, trajectory)
        self.assertEqual(len(state.pairs), 25)
        self.assertAlmostEqual(state.pairs[0][0][0], 0.3)
        self.assertAlmostEqual(state.pairs[0][1][0], 0.0)
        trajectory.poses[0].pose.position.x = 0.4
        Alignment.on_trajectory(state, trajectory)
        self.assertAlmostEqual(state.pairs[0][0][0], 0.4)
        self.assertAlmostEqual(state.pairs[0][1][0], 0.0)


if __name__ == "__main__":
    unittest.main()

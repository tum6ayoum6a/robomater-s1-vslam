"""Exercise real mapper callbacks and journal without starting DDS or Gazebo."""

import copy
import json
import sys
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from builtin_interfaces.msg import Time as Stamp
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as Trajectory
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from observation_history import ObservationHistory
from obstacle_grid import ObstacleGrid
from obstacle_mapping import Mapping


class TestMapReprojection(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        m = Mapping.__new__(Mapping)
        m.history_directory = Path(self.temp.name)
        m.history_limit = 1024**2
        m.history = m.new_history()
        m.map_session = "session"
        m.map_revision = 1
        m.built_revision = 1
        m.grid = ObstacleGrid(size=6)
        m.floor_z = -0.115
        m.trajectory = {1.0: np.array([0.0, 0.0, 0.0]), 2.0: np.array([0.1, 0.0, 0.0])}
        m.trajectory_stamp = 2.0
        m.expected_trajectory_stamp = 2.0
        m.rebuild_pending = False
        m.rebuild_job = None
        m.rebuild_reason = "ready"
        m.last_visual_xyz = np.empty((0, 3))
        m.camera_enabled = True
        m.pending_odom = deque()
        m.pending_range = deque()
        m.pending_depth = deque()
        m.raw_poses = deque()
        m.usable = True
        m.status_wall = time.monotonic()
        m.tof_mapping_enabled = False
        m.get_logger = lambda: Mock()
        m.get_clock = lambda: Mock(now=lambda: Mock(to_msg=lambda: Stamp()))
        m.pub = Mock()
        m.navigation_map = Mock()
        m.tof_map = Mock()
        m.visual_map = Mock()
        m.source_status = Mock()
        self.display = []
        self.navigation = []
        m.pub.publish.side_effect = lambda msg: self.display.append(copy.deepcopy(msg))
        m.navigation_map.publish.side_effect = lambda msg: self.navigation.append(
            copy.deepcopy(msg)
        )
        for t, p in m.trajectory.items():
            payload = np.array([[0.025 - p[0], 0.025, 1, 0, 0.05]])
            m.history.append("camera", t, t, p, p, payload)
        job = m.history.rebuild(m.trajectory, size=6)
        while not job.step():
            pass
        m.grid = job.grid
        self.node = m

    def tearDown(self):
        self.node.history.close()
        self.temp.cleanup()

    def status(self, revision=2, usable=True, stamp=3, session="session"):
        self.node.status(
            String(
                data=json.dumps(
                    dict(
                        map_revision=revision,
                        map_session=session,
                        usable=usable,
                        map_trajectory_stamp_s=stamp,
                        map_revision_stamp_s=2.5,
                    )
                )
            )
        )

    def trajectory(self, stamp=3, include_first=True):
        path = Trajectory()
        path.header.frame_id = "map"
        path.header.stamp.sec = stamp
        for t, x in [(1, 1.0), (2, 1.1)]:
            if t == 1 and not include_first:
                continue
            p = PoseStamped()
            p.header.stamp.sec = t
            p.pose.position.x = x
            p.pose.orientation.w = 1.0
            path.poses.append(p)
        self.node.optimized_trajectory(path)

    def test_old_white_display_survives_while_navigation_is_blocked(self):
        m = self.node
        before = m.grid.data().copy()
        self.status(usable=False)
        m.publish()
        np.testing.assert_array_equal(m.grid.data(), before)
        self.assertIn(0, self.display[-1].data)
        self.assertEqual(set(self.navigation[-1].data), {100})
        source = json.loads(m.source_status.publish.call_args.args[0].data)
        self.assertFalse(source["map_ready"])
        self.assertEqual(source["history_observations"], 2)

    def test_rebuild_waits_for_matching_trajectory_and_current_obstacles(self):
        m = self.node
        old = m.grid
        self.status()
        m.rebuild_step()
        self.assertIs(m.grid, old)
        self.trajectory()
        m.rebuild_step()
        self.assertIs(m.grid, old)
        self.assertEqual(m.rebuild_reason, "waiting for refined landmark snapshot")
        m.last_visual_xyz = np.empty((0, 3))
        while m.rebuild_pending:
            m.rebuild_step()
        self.assertIsNot(m.grid, old)
        self.assertTrue(m.ready())
        self.assertEqual((m.grid.data() == 0).sum(), 1)
        yy, xx = np.where(m.grid.data() == 0)
        self.assertAlmostEqual(float(m.grid.x[yy[0], xx[0]]), 1.025)
        self.assertEqual(m.history.count, 2)

    def test_missing_anchor_keeps_previous_grid_until_full_history_arrives(self):
        m = self.node
        old = m.grid
        self.status()
        self.trajectory(include_first=False)
        m.last_visual_xyz = np.empty((0, 3))
        m.rebuild_step()
        self.assertIs(m.grid, old)
        self.assertIn("historical", m.rebuild_reason)
        self.trajectory(stamp=4)
        self.status(stamp=4)
        m.last_visual_xyz = np.empty((0, 3))
        while m.rebuild_pending:
            m.rebuild_step()
        self.assertTrue(m.ready())

    def test_true_session_reset_archives_instead_of_merging_unrelated_maps(self):
        m = self.node
        old_path = m.history.path
        self.status(session="different")
        self.assertEqual(m.history.count, 0)
        self.assertNotEqual(m.history.path, old_path)
        self.assertTrue(old_path.exists())
        archived = ObservationHistory(old_path)
        try:
            self.assertEqual(archived.count, 2)
        finally:
            archived.close()
        self.assertIsNone(m.floor_z)


if __name__ == "__main__":
    unittest.main()

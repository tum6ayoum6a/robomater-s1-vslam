import json
import sys
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

from builtin_interfaces.msg import Time as TimeMessage
from std_msgs.msg import String
from tf2_ros import TransformException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from obstacle_grid import ObstacleGrid
from obstacle_mapping import Mapping


class TestPendingTransforms(unittest.TestCase):
    def test_waiting_frame_reports_existing_confirmed_map(self):
        grid = ObstacleGrid(size=2.0)
        grid.camera_votes[5, 5] = 2
        publisher = Mock()
        state = NS(
            grid=grid,
            map_revision=3,
            floor_status=publisher,
            last_floor_reason="temporary rejection",
            floor_geometry={},
            get_logger=lambda: Mock(),
        )
        Mapping.floor_report(state, state="waiting", reason="temporary rejection")
        data = json.loads(publisher.publish.call_args.args[0].data)
        self.assertEqual(data["confirmed_camera_cells"], 1)
        self.assertEqual(data["map_revision"], 3)

    def test_navigation_map_blocks_unknown_without_changing_display_map(self):
        raw, navigation = [], []
        grid = ObstacleGrid(size=2.0)
        grid.footprint(0, 0, 0)
        grid.tof[0, 0] = True
        state = NS(
            floor_z=-0.115,
            grid=grid,
            get_clock=lambda: NS(now=lambda: NS(to_msg=lambda: TimeMessage())),
            pub=NS(publish=lambda msg: raw.extend(msg.data)),
            navigation_map=NS(publish=lambda msg: navigation.extend(msg.data)),
            tof_map=Mock(),
            visual_map=Mock(),
            source_status=Mock(),
            tof_mapping_enabled=True,
            map_revision=0,
            map_session="test",
            built_revision=0,
            ready=lambda: True,
            map_ready=lambda: True,
            history=NS(count=1, bytes=1, full=False, path="test"),
            rebuild_pending=False,
            rebuild_reason="ready",
            rebuild_job=None,
        )
        Mapping.publish(state)
        self.assertIn(-1, raw)
        self.assertNotIn(-1, navigation)
        self.assertEqual(raw.count(0), navigation.count(0))
        self.assertEqual(navigation[0], 100)
        self.assertEqual(navigation.count(100), raw.count(100) + raw.count(-1))

    def test_future_tf_is_retried_not_dropped(self):
        message = NS(header=NS(frame_id="tof_link", stamp=None))
        received = []
        state = NS(
            ready=lambda: True,
            rebuild_step=lambda: None,
            pending_odom=deque([(time.monotonic(), message)]),
            pending_range=deque([(time.monotonic(), message)]),
            odometry=lambda msg: received.append(("odom", msg)),
            range=lambda msg: received.append(("tof", msg)),
        )

        def missing(*args):
            raise TransformException("future extrapolation")

        state.pose = missing
        Mapping.drain(state)
        self.assertEqual(len(state.pending_odom), 1)
        self.assertEqual(len(state.pending_range), 1)
        self.assertEqual(received, [])
        state.pose = lambda *args: None
        Mapping.drain(state)
        self.assertEqual([kind for kind, _ in received], ["odom", "tof"])
        self.assertFalse(state.pending_odom)
        self.assertFalse(state.pending_range)

    def test_visual_map_revision_retains_grid_until_reprojection(self):
        grid = ObstacleGrid()
        grid.footprint(0.0, 0.0, 0.0)
        state = NS(
            map_revision=1,
            map_session="test",
            history=NS(count=1),
            grid=grid,
            floor_z=-0.115,
            pending_odom=deque([1]),
            pending_range=deque([1]),
            camera_enabled=False,
            get_logger=lambda: Mock(),
        )
        Mapping.status(
            state,
            String(data=json.dumps({"map_revision": 2, "map_session": "test", "usable": False})),
        )
        self.assertIs(state.grid, grid)
        self.assertTrue(state.grid.free.any())
        self.assertEqual(state.floor_z, -0.115)
        self.assertTrue(state.rebuild_pending)
        self.assertFalse(state.pending_odom)
        self.assertFalse(state.pending_range)

    def test_expired_measurements_are_dropped(self):
        state = NS(
            ready=lambda: True,
            rebuild_step=lambda: None,
            pending_odom=deque([(time.monotonic() - 3.0, None)]),
            pending_range=deque(),
            odometry=lambda msg: self.fail("expired"),
            range=lambda msg: self.fail("expired"),
        )
        Mapping.drain(state)
        self.assertFalse(state.pending_odom)


class TestToFMappingSwitch(unittest.TestCase):
    def test_disabling_clears_only_tof_without_fabricating_free_space(self):
        grid = ObstacleGrid(size=2.0)
        grid.tof[1, 1] = True
        grid.visual[2, 2] = True
        grid.camera_votes[3, 3] = 2
        state = NS(
            grid=grid,
            tof_mapping_enabled=True,
            pending_range=deque([object()]),
            rebuild_pending=False,
        )
        result = Mapping.configure_tof_mapping(state, [NS(name="tof_mapping_enabled", value=False)])
        self.assertTrue(result.successful)
        self.assertFalse(grid.tof.any())
        self.assertEqual(grid.data()[1, 1], -1)
        self.assertEqual(grid.data()[2, 2], 100)
        self.assertEqual(grid.data()[3, 3], 0)
        self.assertFalse(state.pending_range)
        Mapping.range(state, None)  # disabled path must not process or add any reading

    def test_source_counts_attribute_overlapping_cells(self):
        grid = ObstacleGrid(size=2.0)
        grid.tof[1, 1] = grid.tof[2, 2] = True
        grid.visual[2, 2] = grid.visual[3, 3] = True
        counts = grid.source_counts()
        self.assertEqual(counts["occupied_total"], 3)
        self.assertEqual(counts["occupied_tof_only"], 1)
        self.assertEqual(counts["occupied_visual_only"], 1)
        self.assertEqual(counts["occupied_overlap"], 1)


if __name__ == "__main__":
    unittest.main()

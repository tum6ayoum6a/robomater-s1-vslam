"""Guard checks without DDS or a running simulator."""

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from builtin_interfaces.msg import Time as TimeMessage
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.clock import ClockType
from rclpy.time import Time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from navigation_guard import Guard


class TestGuard(unittest.TestCase):
    def make_guard(self):
        guard = Guard.__new__(Guard)
        guard.command = Twist()
        guard.command.linear.x = 0.1
        guard.command_wall = guard.status_wall = guard.tof_wall = guard.map_wall = time.monotonic()
        guard.map_source = {"map_ready": True, "map_revision": 1, "map_session": "test"}
        guard.map_source_wall = time.monotonic()
        guard.localization_map_revision = 1
        guard.localization_map_session = "test"
        guard.usable = True
        guard.wheel_slipping = False
        guard.wheel_stop_latched = False
        guard.recovery_generation = guard.wheel_stop_generation = 0
        guard.wheel_wall = time.monotonic()
        guard.distance = 1.0
        guard.grid = OccupancyGrid()
        guard.grid.info.width = guard.grid.info.height = 100
        guard.grid.info.resolution = 0.05
        guard.grid.info.origin.position.x = guard.grid.info.origin.position.y = -2.5
        guard.grid.data = np.zeros(10000, dtype=np.int8).tolist()
        transform = NS(translation=NS(x=0.0, y=0.0), rotation=NS(w=1.0, x=0.0, y=0.0, z=0.0))
        guard.get_clock = lambda: NS(now=lambda: Time(clock_type=ClockType.ROS_TIME))
        guard.tf = NS(
            lookup_transform=lambda *args: NS(transform=transform, header=NS(stamp=TimeMessage()))
        )
        return guard

    def test_wheel_slip_and_stale_diagnostics_stop_navigation(self):
        guard = self.make_guard()
        guard.wheel_slipping = True
        self.assertIn("wheel localization", guard.reason())
        guard.wheel_slipping = False
        guard.wheel_wall = 0.0
        self.assertIn("wheel localization", guard.reason())

    def test_slip_stop_needs_zero_command_before_resuming(self):
        from std_msgs.msg import String

        guard = self.make_guard()
        guard.wheel_status(String(data='{"slipping": true}'))
        guard.wheel_status(String(data='{"slipping": false}'))
        self.assertIn("wheel localization", guard.reason())
        guard.receive(Twist())
        self.assertFalse(guard.wheel_stop_latched)
        self.assertEqual(guard.reason(), "allowed")

    def test_invalid_wheel_diagnostic_cannot_release_stop(self):
        from std_msgs.msg import String

        guard = self.make_guard()
        for payload in ("invalid json", "{}", "[]"):
            guard.wheel_status(String(data=payload))
            self.assertIn("wheel localization", guard.reason())

    def test_old_display_grid_cannot_drive_during_replay_or_after_revision(self):
        for update in ({"map_ready": False}, {"map_revision": 2}, {"map_session": "other"}):
            guard = self.make_guard()
            guard.map_source.update(update)
            self.assertIn("replay pending", guard.reason())
        guard = self.make_guard()
        guard.map_source_wall = 0
        self.assertIn("replay pending", guard.reason())

    def test_verified_relocalization_releases_gate_for_a_new_goal(self):
        from std_msgs.msg import String

        guard = self.make_guard()
        guard.wheel_stop_latched = True
        guard.status(
            String(
                data='{"usable":true,"map_revision":1,"map_session":"test","recovery_generation":0}'
            )
        )
        self.assertTrue(guard.wheel_stop_latched)
        guard.status(
            String(
                data='{"usable":true,"map_revision":1,"map_session":"test","recovery_generation":1}'
            )
        )
        self.assertFalse(guard.wheel_stop_latched)

    def test_known_corridor_passes(self):
        self.assertEqual(self.make_guard().reason(), "allowed")

    def test_unknown_and_occupied_stop(self):
        for value in (-1, 100):
            guard = self.make_guard()
            guard.grid.data = [value] * 10000
            self.assertIn("unknown or occupied", guard.reason())

    def test_current_footprint_raster_boundary_does_not_block_departure(self):
        guard = self.make_guard()
        data = np.asarray(guard.grid.data).reshape(100, 100)
        data[:, 46] = -1  # cell [-.20, -.15): currently under the rear of the body
        guard.grid.data = data.ravel().tolist()
        self.assertEqual(guard.reason(), "allowed")
        # Occupied remains blocked even under the current footprint.
        data[:, 46] = 100
        guard.grid.data = data.ravel().tolist()
        self.assertIn("occupied", guard.reason())

    def test_stale_and_lost_stop(self):
        for field in ("command_wall", "tof_wall", "status_wall", "map_wall"):
            guard = self.make_guard()
            setattr(guard, field, 0.0)
            self.assertNotEqual(guard.reason(), "allowed")
        guard = self.make_guard()
        guard.usable = False
        self.assertNotEqual(guard.reason(), "allowed")

    def test_close_obstacle_and_nonfinite_stop(self):
        guard = self.make_guard()
        guard.distance = 0.3
        self.assertIn("ToF obstacle", guard.reason())
        guard.distance = 2.0
        guard.command.linear.x = float("nan")
        self.assertEqual(guard.reason(), "nonfinite command")


if __name__ == "__main__":
    unittest.main()

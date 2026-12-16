import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from nav2_msgs.srv import ManageLifecycleNodes
from navigation_startup import activation_command, readiness


class TestNavigationStartup(unittest.TestCase):
    def test_waits_for_delayed_monocular_initialization(self):
        self.assertTrue(readiness({"usable": False}, 0.1, 0.1, 0.01))
        self.assertEqual(readiness({"usable": True}, 0.1, 0.1, 0.01), "")

    def test_rejects_stale_inputs_and_missing_transform(self):
        for status_age, map_age, tf_age in [
            (3, 0.1, 0.1),
            (0.1, 4, 0.1),
            (0.1, 0.1, None),
            (0.1, 0.1, 0.4),
            (0.1, 0.1, -1),
        ]:
            self.assertTrue(readiness({"usable": True}, status_age, map_age, tf_age))

    def test_recovery_from_failed_previous_bringup(self):
        self.assertEqual(activation_command(["inactive"] * 4), ManageLifecycleNodes.Request.RESUME)
        self.assertEqual(
            activation_command(["unconfigured"] * 4), ManageLifecycleNodes.Request.STARTUP
        )
        self.assertEqual(
            activation_command(["active", "inactive", "unconfigured", "inactive"]),
            ManageLifecycleNodes.Request.RESET,
        )
        self.assertIsNone(activation_command(["active"] * 4))

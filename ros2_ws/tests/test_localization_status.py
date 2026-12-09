import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from localization_status import status_stage


class StatusTests(unittest.TestCase):
    def test_initialization_stages_are_distinguished(self):
        self.assertEqual(status_stage(0, 0, 0, False, False, 0)[0], "waiting_camera")
        self.assertEqual(status_stage(10, 0, 0, False, False, 0)[0], "waiting_odometry")
        self.assertEqual(
            status_stage(10, 10, 0, False, False, 0)[0], "waiting_visual_initialization"
        )
        self.assertEqual(status_stage(10, 10, 10, False, False, 0)[0], "calibrating_scale")

    def test_ready_requires_current_pose_and_nonempty_cloud(self):
        self.assertEqual(status_stage(10, 10, 10, True, False, 100)[0], "visual_unavailable")
        self.assertEqual(status_stage(10, 10, 10, True, True, 0)[0], "waiting_confirmed_landmarks")
        self.assertEqual(status_stage(10, 10, 10, True, True, 100)[0], "ready")


if __name__ == "__main__":
    unittest.main()

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from visual_quality import RecoveryConsensus, VisualQuality


def pose(x=0.0, yaw=0.0):
    p = np.eye(4)
    p[0, 3] = x
    p[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    return p


def tracking(t):
    return dict(
        stamp_ros_s=t,
        state="Tracking",
        pose_valid=True,
        matched_landmarks=60,
        reprojection_inliers=50,
        tracked_grid_cells=6,
        reprojection_median_px=0.8,
        tracked_landmark_ids=list(range(50)),
    )


class TestVisualQuality(unittest.TestCase):
    def test_tracking_and_many_keypoints_are_not_enough(self):
        q = VisualQuality()
        self.assertFalse(
            q.check(dict(state="Tracking", pose_valid=True, keypoints=2000), 1, pose(), pose())
        )
        self.assertIn("reprojection", q.diagnostics["reason"])

    def test_spatial_coverage_and_residuals_gate_pose(self):
        for key, value in [
            ("tracked_grid_cells", 2),
            ("reprojection_median_px", 4),
            ("reprojection_inliers", 12),
        ]:
            q = VisualQuality()
            d = tracking(1)
            d[key] = value
            self.assertFalse(q.check(d, 1, pose(), pose()))

    def test_three_independent_frames_confirm_a_real_turn(self):
        q = VisualQuality()
        for i in range(8):
            t = i * 0.1
            p = pose(0.04 * t, 0.4 * t)
            ready = q.check(tracking(t), t, p, p)
            if ready:
                q.commit(t, p, p)
            self.assertEqual(ready, i >= 2)

    def test_single_bad_motion_does_not_update_accepted_history(self):
        q = VisualQuality()
        for i in range(5):
            t = i * 0.1
            if q.check(tracking(t), t, pose(), pose()):
                q.commit(t, pose(), pose())
        count = len(q.history)
        self.assertFalse(q.check(tracking(0.5), 0.5, pose(), pose(yaw=math.radians(30))))
        self.assertEqual(len(q.history), count)
        self.assertIn("motion inconsistent", q.diagnostics["reason"])

    def test_duplicate_stamp_cannot_confirm_a_sequence(self):
        q = VisualQuality()
        for _ in range(10):
            self.assertFalse(q.check(tracking(1), 1, pose(), pose()))
        self.assertFalse(q.ready)

    def test_recovery_needs_old_matches_geometry_and_optimized_pose(self):
        for missing in ["eligible", "geometry_ok", "optimized_ok", "old_matches"]:
            q = RecoveryConsensus()
            options = dict(
                eligible=True,
                geometry_ok=True,
                old_matches=30,
                optimized_ok=True,
                yaw_innovation=0.0,
                translation_innovation=0.8,
            )
            options[missing] = 0 if missing == "old_matches" else False
            for i in range(20):
                self.assertFalse(q.consider(i * 0.1, pose(0.8), pose(), **options))

    def test_stable_verified_translation_can_replace_a_stale_wheel_correction(self):
        q = RecoveryConsensus()
        accepted = False
        for i in range(15):
            accepted = q.consider(
                i * 0.1,
                pose(0.8),
                pose(),
                eligible=True,
                geometry_ok=True,
                old_matches=30,
                optimized_ok=True,
                yaw_innovation=0.0,
                translation_innovation=0.8,
            )
        self.assertTrue(accepted)

    def test_stable_ninety_degree_flip_is_never_recovery(self):
        q = RecoveryConsensus()
        for i in range(30):
            self.assertFalse(
                q.consider(
                    i * 0.1,
                    pose(0.8, math.pi / 2),
                    pose(),
                    eligible=True,
                    geometry_ok=True,
                    old_matches=100,
                    optimized_ok=True,
                    yaw_innovation=math.pi / 2,
                    translation_innovation=0.8,
                )
            )


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from floor_geometry import propagate_visual_pose, visible_floor_landmarks


class TestFloorDiagnostics(unittest.TestCase):
    def setUp(self):
        self.camera = np.eye(4)
        self.camera[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        self.camera[:3, 3] = [0, 0, 0.3]
        self.k = np.array([[300, 0, 320], [0, 300, 240], [0, 0, 1]])

    def test_wall_only_is_reported_without_inventing_floor(self):
        d = {}
        p = visible_floor_landmarks(
            [[1, 0, 0.3], [1, 0.1, 0.4]], self.camera, self.k, (480, 640), 0, diagnostics=d
        )
        self.assertEqual(len(p), 0)
        self.assertEqual(d["in_image"], 2)
        self.assertEqual(d["near_floor_in_image"], 0)
        self.assertGreater(d["nearest_floor_height_error_m"], 0.2)

    def test_turning_back_reveals_floor_and_barrel_mask_excludes_it(self):
        d = {}
        p = visible_floor_landmarks([[1, 0, 0]], self.camera, self.k, (480, 640), 0, diagnostics=d)
        self.assertEqual(len(p), 1)
        self.assertEqual(d["visible_floor_patches"], 1)
        p = visible_floor_landmarks(
            [[1, 0, 0]],
            self.camera,
            self.k,
            (480, 640),
            0,
            diagnostics=d,
            visibility_mask=np.zeros((480, 640)),
        )
        self.assertEqual(len(p), 0)
        self.assertEqual(d["unmasked"], 0)

    def test_visual_pose_is_compensated_at_image_time(self):
        raw = np.eye(4)
        raw[:3, 3] = [1, 2, 0]
        before = np.eye(4)
        after = np.eye(4)
        after[1, 3] = 0.03
        out = propagate_visual_pose(raw, before, after, 0.2)
        np.testing.assert_allclose(out[:3, 3], [1, 2.03, 0])
        np.testing.assert_allclose(raw[:3, 3], [1, 2, 0])
        with self.assertRaises(ValueError):
            propagate_visual_pose(raw, before, after, 0.3)
        after[0, 3] = 0.3
        with self.assertRaises(ValueError):
            propagate_visual_pose(raw, before, after, 0.1)

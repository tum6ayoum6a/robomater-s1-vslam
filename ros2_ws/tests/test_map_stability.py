import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from map_stability import MapStability


class TestRevisions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9)
        self.points = rng.normal(size=(100, 3))
        self.ids = np.arange(100, dtype=np.uint32)
        self.obs = np.full(100, 3)

    def ready(self):
        state = MapStability()
        for _ in range(4):
            state.observe(self.ids, self.points, self.obs)
        self.assertTrue(state.ready)
        return state

    def test_early_translation_revision_pauses_until_stable(self):
        state = self.ready()
        moved = self.points + [0.17, 0, 0]
        self.assertTrue(state.observe(self.ids, moved, self.obs))
        self.assertFalse(state.ready)
        for _ in range(3):
            self.assertFalse(state.observe(self.ids, moved, self.obs))
        self.assertTrue(state.ready)

    def test_gradual_change_is_measured_against_last_stable_anchor(self):
        state = self.ready()
        self.assertFalse(state.observe(self.ids, self.points + [0.03, 0, 0], self.obs))
        self.assertTrue(state.observe(self.ids, self.points + [0.06, 0, 0], self.obs))
        self.assertFalse(state.ready)

    def test_rotation_revision_and_id_loss(self):
        state = self.ready()
        a = np.radians(3.0)
        r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        self.assertTrue(state.observe(self.ids, self.points @ r.T, self.obs))
        state = self.ready()
        self.assertTrue(state.observe(self.ids + 1000, self.points, self.obs))
        self.assertFalse(state.ready)

    def test_new_points_and_few_outliers_do_not_revise_map(self):
        state = self.ready()
        points = self.points.copy()
        points[:10] += 0.4
        self.assertFalse(state.observe(self.ids, points, self.obs))
        self.assertTrue(state.ready)


if __name__ == "__main__":
    unittest.main()

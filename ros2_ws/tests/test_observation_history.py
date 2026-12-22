import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from observation_history import ObservationHistory


class TestObservationHistory(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "history.sqlite3"
        self.history = ObservationHistory(self.path)
        self.anchors = {1.0: np.array([0.0, 0.0, 0.0]), 2.0: np.array([0.1, 0.0, 0.0])}
        y, x = np.mgrid[-0.375:0.4:0.05, -0.375:0.4:0.05]
        self.world = np.column_stack([x.ravel(), y.ravel()])

    def tearDown(self):
        self.history.close()
        self.directory.cleanup()

    def floor(self):
        for stamp, pose in self.anchors.items():
            local = self.world - pose[:2]
            payload = np.column_stack(
                [local, np.ones(len(local)), np.zeros(len(local)), np.full(len(local), 0.05)]
            )
            self.assertTrue(self.history.append("camera", stamp, stamp, pose, pose, payload))

    def build(self, anchors=None, tof=False):
        job = self.history.rebuild(
            self.anchors if anchors is None else anchors, size=6.0, tof_enabled=tof
        )
        for _ in range(1000):
            if job.step():
                return job.grid
        self.fail("rebuild failed to complete")

    def test_global_rotation_reprojects_patches_without_erasing_area(self):
        self.floor()
        before = self.build()
        angle = math.radians(30)
        r = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        moved = {
            t: np.r_[p[:2] @ r.T + np.array([1.2, 0.7]), p[2] + angle]
            for t, p in self.anchors.items()
        }
        after = self.build(moved)
        self.assertGreater((after.data() == 0).sum(), 0.9 * (before.data() == 0).sum())
        self.assertEqual(after.data()[60, 60], -1)
        self.assertGreater((after.data() == 0).sum(), 200)

    def test_individual_anchor_refinement_is_not_a_single_grid_shift(self):
        # Two independent observations at each of two separated regions.
        for stamp, x in [(1.0, -0.8), (2.0, -0.7), (3.0, 0.8), (4.0, 0.9)]:
            anchor = np.array([x, 0.0, 0.0])
            self.anchors[stamp] = anchor
            points = (
                np.array([[0.025 - x, 0.025, 1.0, 0.0, 0.05]])
                if stamp < 3
                else np.array([[1.025 - x, 0.025, 1.0, 0.0, 0.05]])
            )
            self.history.append("camera", stamp, stamp, anchor, anchor, points)
        updated = {t: p.copy() for t, p in self.anchors.items()}
        for t in [1.0, 2.0]:
            updated[t][1] += 0.5
        for t in [3.0, 4.0]:
            updated[t][1] -= 0.5
        grid = self.build(updated)
        self.assertEqual((grid.data() == 0).sum(), 2)
        y, x = np.where(grid.data() == 0)
        np.testing.assert_allclose(sorted(grid.y[y, x]), [-0.475, 0.525], atol=0.001)

    def test_repeated_rebuild_does_not_accumulate_resampling_error(self):
        self.floor()
        updated = {t: p + np.array([0.123, 0.087, 0.12]) for t, p in self.anchors.items()}
        a = self.build(updated).data()
        b = self.build(updated).data()
        np.testing.assert_array_equal(a, b)
        self.assertEqual(self.history.count, 2)

    def test_blocked_evidence_revokes_historical_camera_votes(self):
        self.floor()
        self.history.append(
            "camera", 3, 1, self.anchors[1], self.anchors[1], [[0.025, 0.025, -1, 0, 0.05]]
        )
        grid = self.build()
        index = int((0.025 - grid.origin) / grid.resolution)
        self.assertEqual(grid.data()[index, index], -1)
        self.assertGreater((grid.data() == 0).sum(), 200)

    def test_tof_history_is_excluded_when_disabled(self):
        self.history.append("tof", 1, 1, self.anchors[1], self.anchors[1], [1.0, 0.35])
        self.assertFalse(self.build().tof.any())
        self.assertTrue(self.build(tof=True).tof.any())

    def test_duplicate_frame_is_not_an_independent_observation(self):
        self.floor()
        self.assertFalse(
            self.history.append(
                "camera", 1, 1, self.anchors[1], self.anchors[1], [[0.025, 0.025, 1, 0, 0.05]]
            )
        )
        self.assertEqual(self.history.count, 2)

    def test_storage_limit_never_evicts_old_observations(self):
        self.floor()
        count = self.history.count
        self.history.max_bytes = self.history.bytes
        self.assertFalse(self.history.append("body", 3, 1, self.anchors[1], self.anchors[1], []))
        self.assertTrue(self.history.full)
        self.assertEqual(self.history.count, count)
        self.assertGreater((self.build().data() == 0).sum(), 200)

    def test_missing_anchor_does_not_produce_partial_ready_grid(self):
        self.floor()
        job = self.history.rebuild({1.0: self.anchors[1]})
        self.assertEqual(job.missing, {2.0})
        self.assertFalse(job.step())
        self.assertFalse(job.done)

    def test_journal_survives_reopen(self):
        self.floor()
        expected = self.build().data()
        self.history.close()
        self.history = ObservationHistory(self.path)
        self.assertEqual(self.history.count, 2)
        np.testing.assert_array_equal(self.build().data(), expected)


if __name__ == "__main__":
    unittest.main()

import sys
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

from tf2_ros import TransformException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from obstacle_mapping import Mapping


class TestPendingTransforms(unittest.TestCase):
    def test_future_tf_is_retried_not_dropped(self):
        message = NS(header=NS(frame_id="tof_link", stamp=None))
        received = []
        state = NS(
            ready=lambda: True,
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

    def test_expired_measurements_are_dropped(self):
        state = NS(
            ready=lambda: True,
            pending_odom=deque([(time.monotonic() - 3.0, None)]),
            pending_range=deque(),
            odometry=lambda msg: self.fail("expired"),
            range=lambda msg: self.fail("expired"),
        )
        Mapping.drain(state)
        self.assertFalse(state.pending_odom)


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
from sensor_msgs.msg import PointField
from sensor_msgs_py.point_cloud2 import create_cloud, read_points
from std_msgs.msg import Header

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
from map_anchors import MapAnchors
from map_stability import MapStability
from metric_alignment import Alignment


class TestMetricLandmarks(unittest.TestCase):
    def test_ids_and_observations_survive_metric_transform(self):
        fields = [
            PointField(
                name=n,
                offset=i * 4,
                datatype=PointField.FLOAT32 if i < 3 else PointField.UINT32,
                count=1,
            )
            for i, n in enumerate(("x", "y", "z", "observations", "landmark_id"))
        ]
        source = create_cloud(
            Header(frame_id="visual_map"), fields, [(1.0, 2.0, 3.0, 5, 42), (4.0, 5.0, 6.0, 8, 73)]
        )
        state = NS(
            map_stability=MapStability(),
            publish_optimized_trajectory=Mock(),
            map_epoch=0,
            solution=(2.0, np.eye(3), np.array([1.0, 0.0, -1.0]), 0.0, 20),
            reason="Aligned;",
            cloud_pub=Mock(),
            raw_metric_cloud_pub=Mock(),
            tracking={},
            map_anchors=MapAnchors(),
            metric_minimum=3,
            metric_radius=0.0,
            metric_neighbors=3,
        )
        Alignment.cloud(state, source)
        output = state.cloud_pub.publish.call_args.args[0]
        result = read_points(output)
        self.assertEqual(output.header.frame_id, "map")
        self.assertEqual(source.header.frame_id, "visual_map")
        np.testing.assert_array_equal(result["landmark_id"], [42, 73])
        np.testing.assert_array_equal(result["observations"], [5, 8])
        np.testing.assert_allclose(
            np.column_stack([result[n] for n in ("x", "y", "z")]),
            [[3.0, 4.0, 5.0], [9.0, 10.0, 11.0]],
        )


if __name__ == "__main__":
    unittest.main()

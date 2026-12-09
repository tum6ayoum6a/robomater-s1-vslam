#!/usr/bin/env python3
"""Filter a published landmark snapshot without changing stella's internal map."""

import json
import math
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud, read_points
from std_msgs.msg import String
from std_srvs.srv import Trigger


def select_landmarks(points, min_observations=3, radius=0.0, min_neighbors=2):
    """Return selection mask; neighbor count excludes self; radius uses map units."""
    xyz = np.column_stack([points[name] for name in ("x", "y", "z")])
    keep = np.isfinite(xyz).all(axis=1) & (points["observations"] >= min_observations)
    indices = np.flatnonzero(keep)
    if radius > 0 and len(indices):
        from scipy.spatial import cKDTree

        selected = xyz[indices]
        counts = cKDTree(selected).query_ball_point(selected, radius, return_length=True) - 1
        keep[indices] = counts >= min_neighbors
    return keep


class LandmarkFilter(Node):
    def __init__(self):
        super().__init__("landmark_filter")
        self.minimum = self.declare_parameter("min_observations", 3).value
        self.radius = self.declare_parameter("radius", 0.0).value
        self.neighbors = self.declare_parameter("min_neighbors", 2).value
        self.output_path = self.declare_parameter(
            "save_path", "artifacts/maps/landmarks_filtered.ply"
        ).value
        if (
            self.minimum < 1
            or not math.isfinite(self.radius)
            or self.radius < 0
            or self.neighbors < 1
        ):
            raise ValueError("Require min_observations>=1, finite radius>=0, min_neighbors>=1")
        if self.radius > 0:
            from scipy.spatial import cKDTree  # noqa: F401
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(PointCloud2, "/visual_slam/landmarks_filtered", qos)
        self.stats = self.create_publisher(String, "/visual_slam/filter_stats", qos)
        self.snapshot = None
        self.create_subscription(PointCloud2, "/visual_slam/landmarks", self.receive, qos)
        self.create_service(Trigger, "/visual_slam/save_filtered_map", self.save)

    def receive(self, cloud):
        if not {"x", "y", "z", "observations"}.issubset({f.name for f in cloud.fields}):
            self.snapshot = None
            self.get_logger().error("Landmark cloud lacks observations; rebuild stella ROS wrapper")
            return
        points = read_points(cloud, skip_nans=False).reshape(-1)
        keep = select_landmarks(points, self.minimum, self.radius, self.neighbors)
        selected = points[keep]
        self.snapshot = selected.copy()
        self.pub.publish(create_cloud(cloud.header, cloud.fields, selected))
        self.stats.publish(
            String(
                data=json.dumps(
                    {
                        "raw": len(points),
                        "filtered": len(selected),
                        "min_observations": self.minimum,
                        "radius_map_units": self.radius,
                        "min_neighbors": self.neighbors,
                    }
                )
            )
        )

    def save(self, _request, response):
        if self.snapshot is None or not len(self.snapshot):
            response.success = False
            response.message = "No filtered map yet; move the camera and wait for triangulation"
            return response
        path = Path(self.output_path).expanduser().resolve()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            with temporary.open("w") as stream:
                stream.write(
                    "ply\nformat ascii 1.0\ncomment visual_map arbitrary monocular units\n"
                )
                stream.write(f"element vertex {len(self.snapshot)}\n")
                stream.write(
                    "property float x\nproperty float y\nproperty float z\nproperty uint observations\nend_header\n"
                )
                for point in self.snapshot:
                    stream.write(
                        f"{point['x']:.9g} {point['y']:.9g} {point['z']:.9g} {int(point['observations'])}\n"
                    )
            temporary.replace(path)
            response.success = True
            response.message = str(path)
        except OSError as error:
            response.success = False
            response.message = str(error)
        return response


def main():
    rclpy.init()
    node = LandmarkFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Approximate a single ToF reading by the nearest sampled surface in a 20° cone.

This geometric approximation does not model optical return strength or mixed returns.
Internal rays are simulation implementation details, never a navigation scan input.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, Range
from sensor_msgs_py.point_cloud2 import read_points


class ToF(Node):
    def __init__(self):
        super().__init__("tof_range")
        self.pub = self.create_publisher(Range, "/tof/range", qos_profile_sensor_data)
        self.create_subscription(
            PointCloud2, "/tof/internal/points", self.receive, qos_profile_sensor_data
        )

    def receive(self, cloud):
        distances = []
        for p in read_points(cloud, field_names=("x", "y", "z"), skip_nans=True):
            x, y, z = map(float, p)
            if x > 0 and math.hypot(y, z) <= x * math.tan(math.radians(10)) + 1e-6:
                d = math.sqrt(x * x + y * y + z * z)
                if 0.05 <= d <= 8.0:
                    distances.append(d)
        out = Range()
        out.header = cloud.header
        out.header.frame_id = "tof_link"
        out.radiation_type = Range.INFRARED
        out.field_of_view = math.radians(20)
        out.min_range = 0.05
        out.max_range = 8.0
        out.range = round(min(distances), 2) if distances else math.inf
        self.pub.publish(out)


def main():
    rclpy.init()
    node = ToF()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

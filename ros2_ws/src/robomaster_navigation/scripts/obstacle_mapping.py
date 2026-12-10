#!/usr/bin/env python3
"""Portable sensor-only obstacle mapping; no simulator or ground-truth inputs."""

import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry
from obstacle_grid import ObstacleGrid
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, Range
from sensor_msgs_py.point_cloud2 import read_points_numpy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener


class Mapping(Node):
    def __init__(self):
        super().__init__("obstacle_mapping")
        self.grid = ObstacleGrid()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.map_revision = None
        self.usable = False
        self.status_wall = 0.0
        self.odom = None
        self.floor_z = None
        self.last_range_wall = 0.0
        self.pending_odom = deque(maxlen=100)
        self.pending_range = deque(maxlen=100)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(OccupancyGrid, "/obstacles/map", qos)
        self.create_subscription(String, "/localization/status", self.status, qos)
        self.create_subscription(
            Odometry, "/odom", lambda msg: self.pending_odom.append((time.monotonic(), msg)), 10
        )
        self.create_subscription(
            Range,
            "/tof/range",
            lambda msg: self.pending_range.append((time.monotonic(), msg)),
            qos_profile_sensor_data,
        )
        self.create_subscription(PointCloud2, "/localization/landmarks_metric", self.cloud, qos)
        self.create_service(Trigger, "/obstacles/save_map", self.save)
        self.create_service(Trigger, "/obstacles/reset_map", self.reset)
        self.create_timer(1.0, self.publish, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.create_timer(0.05, self.drain, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def drain(self):
        if not self.ready():
            return
        for queue, frame, handler in (
            (self.pending_odom, "base_link", self.odometry),
            (self.pending_range, None, self.range),
        ):
            while queue:
                received, msg = queue[0]
                if time.monotonic() - received > 2.0:
                    queue.popleft()
                    continue
                try:
                    self.pose(frame or msg.header.frame_id, msg.header.stamp)
                except TransformException:
                    break  # Visual map TF lags odom/ToF; retry without inventing timestamps.
                queue.popleft()
                handler(msg)

    def status(self, msg):
        data = json.loads(msg.data)
        revision = data.get("map_revision")
        if revision is not None and self.map_revision is not None and revision != self.map_revision:
            self.grid = ObstacleGrid()
            self.floor_z = None
            self.pending_odom.clear()
            self.pending_range.clear()
            self.get_logger().warning("Cleared obstacle grid after visual map revision")
        self.map_revision = revision
        self.usable = data.get("usable", False)
        self.status_wall = time.monotonic()

    def ready(self):
        return self.usable and time.monotonic() - self.status_wall < 2.0

    def pose(self, frame, stamp):
        return self.tf.lookup_transform("map", frame, Time.from_msg(stamp)).transform

    def odometry(self, msg):
        self.odom = msg
        if not self.ready():
            return
        try:
            t = self.pose("base_link", msg.header.stamp)
        except TransformException:
            return
        q = t.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        # base_link lies above the floor; measured robot geometry, not world ground truth.
        self.floor_z = t.translation.z - 0.115
        self.grid.footprint(t.translation.x, t.translation.y, yaw)

    def range(self, msg):
        if time.monotonic() - self.last_range_wall < 0.2:
            return
        self.last_range_wall = time.monotonic()
        if (
            not self.ready()
            or not math.isfinite(msg.range)
            or not msg.min_range <= msg.range < msg.max_range
        ):
            return
        try:
            t = self.pose(msg.header.frame_id, msg.header.stamp)
        except TransformException:
            return
        q = t.rotation
        # Reject tilted beams: a floor echo is not a vertical obstacle.
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        if abs(pitch) > 0.05:
            return
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.grid.range_arc(t.translation.x, t.translation.y, yaw, msg.range, msg.field_of_view)

    def cloud(self, msg):
        if self.ready() and self.floor_z is not None and msg.header.frame_id == "map":
            self.grid.landmarks(read_points_numpy(msg, field_names=("x", "y", "z")), self.floor_z)

    def publish(self):
        if self.floor_z is None:
            return  # No map frame before the first accepted metric pose.
        msg = OccupancyGrid()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = self.grid.resolution
        msg.info.width = msg.info.height = self.grid.n
        msg.info.origin.position.x = msg.info.origin.position.y = self.grid.origin
        msg.info.origin.orientation.w = 1.0
        msg.data = self.grid.data().ravel().tolist()
        self.pub.publish(msg)

    def reset(self, request, response):
        self.grid = ObstacleGrid()
        self.floor_z = None
        response.success, response.message = (
            True,
            "Grid reset; reset after SLAM/alignment reset as well",
        )
        return response

    def save(self, request, response):
        path = Path("artifacts/maps/obstacles").resolve()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            grid = self.grid.data()
            image = np.where(grid < 0, 205, np.where(grid == 0, 254, 0)).astype("uint8")
            path.with_suffix(".pgm").write_bytes(
                f"P5\n{self.grid.n} {self.grid.n}\n255\n".encode() + np.flipud(image).tobytes()
            )
            path.with_suffix(".yaml").write_text(
                f"image: obstacles.pgm\nmode: trinary\nresolution: {self.grid.resolution}\norigin: [{self.grid.origin}, {self.grid.origin}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
            )
            response.success, response.message = True, str(path.with_suffix(".yaml"))
        except OSError as error:
            response.success, response.message = False, str(error)
        return response


def main():
    rclpy.init()
    node = Mapping()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

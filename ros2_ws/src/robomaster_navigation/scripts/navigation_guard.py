#!/usr/bin/env python3
"""Fail-closed gate for Nav2 commands; manual /cmd_vel is deliberately separate."""

import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Range
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


class Guard(Node):
    def __init__(self):
        super().__init__("navigation_guard")
        self.command = Twist()
        self.command_wall = self.tof_wall = self.status_wall = self.map_wall = 0.0
        self.usable = False
        self.wheel_wall = 0.0
        self.wheel_slipping = True
        self.wheel_stop_latched = False
        self.recovery_generation = self.wheel_stop_generation = 0
        self.distance = 0.0
        self.grid = None
        self.map_source = {}
        self.map_source_wall = 0.0
        self.localization_map_revision = None
        self.localization_map_session = None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.diagnostic = self.create_publisher(String, "/navigation/guard_status", qos)
        self.create_subscription(Twist, "/navigation/cmd_vel", self.receive, 10)
        self.create_subscription(String, "/localization/status", self.status, qos)
        self.create_subscription(String, "/localization/wheel_status", self.wheel_status, 10)
        self.create_subscription(Range, "/tof/range", self.range, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, "/obstacles/map", self.map, qos)
        self.create_subscription(String, "/obstacles/source_status", self.source_status, qos)
        self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.last_reason = None

    def receive(self, msg):
        self.command, self.command_wall = msg, time.monotonic()
        if not self.wheel_slipping and all(
            value == 0.0 for value in (msg.linear.x, msg.linear.y, msg.angular.z)
        ):
            self.wheel_stop_latched = False

    def status(self, msg):
        data = json.loads(msg.data)
        self.usable = data.get("usable", False)
        self.localization_map_revision = data.get("map_revision")
        self.localization_map_session = data.get("map_session")
        self.recovery_generation = int(data.get("recovery_generation", 0))
        if (
            self.usable
            and not self.wheel_slipping
            and self.recovery_generation > self.wheel_stop_generation
        ):
            self.wheel_stop_latched = False
        self.status_wall = time.monotonic()

    def wheel_status(self, msg):
        try:
            report = json.loads(msg.data)
            self.wheel_slipping = report.get("slipping") is not False
        except (ValueError, TypeError, AttributeError):
            self.wheel_slipping = True
        if self.wheel_slipping:
            self.wheel_stop_latched = True
            self.wheel_stop_generation = self.recovery_generation
        self.wheel_wall = time.monotonic()

    def range(self, msg):
        # +Inf means no return, not a guarantee of free space. NaN/invalid stops.
        valid = msg.range == math.inf or (
            math.isfinite(msg.range) and msg.min_range <= msg.range <= msg.max_range
        )
        self.distance = msg.range if valid else 0.0
        self.tof_wall = time.monotonic() if valid else 0.0

    def source_status(self, msg):
        try:
            self.map_source = json.loads(msg.data)
            if not isinstance(self.map_source, dict):
                self.map_source = {}
        except (ValueError, TypeError):
            self.map_source = {}
        self.map_source_wall = time.monotonic()

    def map(self, msg):
        self.grid, self.map_wall = msg, time.monotonic()

    def reason(self):
        now = time.monotonic()
        if now - self.command_wall > 0.3:
            return "command timeout"
        if self.wheel_slipping or self.wheel_stop_latched or now - self.wheel_wall > 1.0:
            return "wheel localization degraded or stale; stop and inspect"
        if not self.usable or now - self.status_wall > 2.0:
            return "visual localization unavailable"
        if (
            now - self.map_source_wall > 3.0
            or not self.map_source.get("map_ready", False)
            or self.map_source.get("map_revision") != self.localization_map_revision
            or self.map_source.get("map_session") != self.localization_map_session
        ):
            return "obstacle map replay pending, mismatched or stale"
        if now - self.tof_wall > 0.5:
            return "ToF stale or invalid"
        if self.distance < 0.45:
            return "ToF obstacle within 0.45 m"
        if self.grid is None or now - self.map_wall > 3.0:
            return "obstacle map unavailable"
        v = self.command
        if not all(math.isfinite(a) for a in (v.linear.x, v.linear.y, v.angular.z)):
            return "nonfinite command"
        if abs(v.linear.x) > 0.16 or abs(v.linear.y) > 0.16 or abs(v.angular.z) > 0.41:
            return "velocity limit exceeded"
        try:
            latest = self.tf.lookup_transform("map", "base_link", Time())
            if (
                self.get_clock().now() - Time.from_msg(latest.header.stamp)
            ).nanoseconds > 300_000_000:
                return "base transform stale"
            t = latest.transform
        except TransformException:
            return "map transform unavailable"
        q = t.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        grid = self.grid
        data = np.asarray(grid.data).reshape(grid.info.height, grid.info.width)
        # Test footprint at multiple future poses. Unknown is blocked, including lateral/reverse.
        for dt in (0.1, 0.3, 0.6, 1.0):
            a = yaw + v.angular.z * dt
            x = t.translation.x + (math.cos(yaw) * v.linear.x - math.sin(yaw) * v.linear.y) * dt
            y = t.translation.y + (math.sin(yaw) * v.linear.x + math.cos(yaw) * v.linear.y) * dt
            for bx in np.linspace(-0.19, 0.19, 9):
                for by in np.linspace(-0.16, 0.16, 8):
                    wx, wy = (
                        x + math.cos(a) * bx - math.sin(a) * by,
                        y + math.sin(a) * bx + math.cos(a) * by,
                    )
                    ix = int(math.floor((wx - grid.info.origin.position.x) / grid.info.resolution))
                    iy = int(math.floor((wy - grid.info.origin.position.y) / grid.info.resolution))
                    if not (0 <= ix < grid.info.width and 0 <= iy < grid.info.height):
                        return "predicted footprint outside map"
                    value = data[iy, ix]
                    if value == -1:
                        # The current physical footprint is occupied by the robot itself.
                        # A boundary cell may have its centre outside the surveyed rectangle;
                        # do not confuse raster rounding with entering new space.
                        dx, dy = wx - t.translation.x, wy - t.translation.y
                        current_x = math.cos(yaw) * dx + math.sin(yaw) * dy
                        current_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
                        if abs(current_x) <= 0.20 and abs(current_y) <= 0.17:
                            continue
                    if value != 0:
                        return f"predicted footprint intersects unknown or occupied space (cell={int(value)}, x={wx:.2f}, y={wy:.2f})"
        return "allowed"

    def tick(self):
        reason = self.reason()
        # Only publish while Nav2 recently sent commands (including its explicit stop).
        # A final zero on transition to timeout is needed for downstream drivers.
        if time.monotonic() - self.command_wall < 0.5:
            self.pub.publish(self.command if reason == "allowed" else Twist())
        if reason != self.last_reason:
            self.diagnostic.publish(String(data=reason))
            self.last_reason = reason


def main():
    rclpy.init()
    node = Guard()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

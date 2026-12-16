#!/usr/bin/env python3
"""Optional, bounded startup motion for the known Gazebo room, never the real robot."""

import json
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String


def main():
    rclpy.init()
    node = Node("bootstrap_slam")
    state = {}
    simulation_verified = False
    pub = node.create_publisher(Twist, "/cmd_vel", 10)
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    status = node.create_publisher(String, "/simulation/bootstrap_status", qos)
    node.create_subscription(
        Odometry, "/odom", lambda m: state.update(odom=m), qos_profile_sensor_data
    )
    node.create_subscription(
        String, "/localization/status", lambda m: state.update(localization=json.loads(m.data)), qos
    )

    node.create_subscription(
        String,
        "/localization/inertial_status",
        lambda m: state.update(inertial=json.loads(m.data)),
        10,
    )

    def announce(stage):
        status.publish(String(data=stage))
        node.get_logger().info("Simulation bootstrap: " + stage)

    def ready():
        s = state.get("localization", {})
        return s.get("usable", False) and s.get("metric_points", 0) > 10

    def seconds():
        stamp = state["odom"].header.stamp
        return stamp.sec + stamp.nanosec * 1e-9

    try:
        deadline = time.monotonic() + 60
        while "odom" not in state or node.count_publishers("/ground_truth/odom") == 0:
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() > deadline:
                raise RuntimeError(
                    "Gazebo ground-truth publisher and local odometry required (simulation only)"
                )
        p = state["odom"].pose.pose.position
        q = state["odom"].pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if math.hypot(p.x, p.y) > 0.15 or abs(yaw) > 0.15:
            raise RuntimeError("Bootstrap only starts at the initial room pose; restart simulation")
        simulation_verified = True
        announce("calibrating IMU: hold stationary")
        deadline = time.monotonic() + 30
        while not state.get("inertial", {}).get("calibrated", False):
            pub.publish(Twist())
            rclpy.spin_once(node, timeout_sec=0.05)
            if time.monotonic() > deadline:
                raise RuntimeError("IMU stationary calibration failed; inspect inertial_status")
        announce("moving: do not run teleop until bootstrap finishes")
        segments = [(-0.12, 0.0, 7), (0.0, 0.12, 5), (0.12, 0.0, 5)] + [
            (-0.12, 0.0, 4),
            (0.0, -0.12, 4),
        ] * 2
        for x, y, duration in segments:
            if ready():
                break
            start = seconds()
            deadline = time.monotonic() + duration * 40 + 30
            command = Twist()
            command.linear.x, command.linear.y = x, y
            while seconds() - start < duration and not ready():
                p = state["odom"].pose.pose.position
                if math.hypot(p.x, p.y) > 2.0:
                    raise RuntimeError("Bootstrap left the bounded startup area")
                pub.publish(command)
                rclpy.spin_once(node, timeout_sec=0.05)
                if time.monotonic() > deadline:
                    raise RuntimeError("Bootstrap motion timed out")
        pub.publish(Twist())
        deadline = time.monotonic() + 10
        while not ready() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not ready():
            raise RuntimeError(
                "No metric map after bounded startup motion; inspect tracking_status"
            )
        announce("done")
        # Allow connected subscribers to receive the final state before publisher teardown.
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        announce("failed: " + str(error))
        raise
    finally:
        if simulation_verified and rclpy.ok():
            pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

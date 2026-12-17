#!/usr/bin/env python3
"""Bounded DDS integration fixture. Synthetic sensor inputs, NOT a Gazebo accuracy test.

Run alone in a separate ROS_DOMAIN_ID, after building the workspace. Owns its launch.
"""

import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, Range
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


class Fixture(Node):
    def __init__(self):
        super().__init__("sensor_navigation_fixture")
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status = self.create_publisher(String, "/localization/status", qos)
        self.ranges = self.create_publisher(Range, "/tof/range", qos_profile_sensor_data)
        self.clouds = self.create_publisher(PointCloud2, "/localization/landmarks_metric", qos)
        self.odom = self.create_publisher(Odometry, "/odom", 10)
        self.command = Twist()
        self.last_command = 0.0
        self.create_subscription(Twist, "/cmd_vel", self.receive, 10)
        self.grid = None
        self.create_subscription(OccupancyGrid, "/obstacles/map", self.map, qos)
        self.guard = ""
        self.create_subscription(String, "/navigation/guard_status", self.guard_status, 10)
        self.static = StaticTransformBroadcaster(self)
        self.dynamic = TransformBroadcaster(self)
        transforms = []
        for parent, child, x, z in [("map", "odom", 0.0, 0.0), ("base_link", "tof_link", 0.2, 0.2)]:
            tf = TransformStamped()
            tf.header.frame_id, tf.child_frame_id = parent, child
            tf.transform.translation.x, tf.transform.translation.z = x, z
            tf.transform.rotation.w = 1.0
            transforms.append(tf)
        self.map_transform = transforms[0]
        self.initialization_delay = float(os.environ.get("ROBOMASTER_TEST_INIT_DELAY_S", "0"))
        self.static.sendTransform(transforms[1:] if self.initialization_delay else transforms)
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.x = self.y = self.yaw = 0.0
        self.distance = 3.0
        self.usable = True

    def lifecycle_states(self):
        clients = [
            self.create_client(GetState, "/" + name + "/get_state")
            for name in ("controller_server", "planner_server", "behavior_server", "bt_navigator")
        ]
        pending = [c.call_async(GetState.Request()) for c in clients]
        end = time.monotonic() + 5
        while not all(f.done() for f in pending) and time.monotonic() < end:
            self.tick()
        states = [
            f.result().current_state.label if f.done() and f.result() else "no response"
            for f in pending
        ]
        for c in clients:
            self.destroy_client(c)
        return states

    def receive(self, msg):
        self.command, self.last_command = msg, time.monotonic()

    def map(self, msg):
        self.grid = msg

    def guard_status(self, msg):
        self.guard = msg.data

    def tick(self, integrate=False):
        if getattr(self, "process", None) is not None and self.process.poll() is not None:
            raise RuntimeError("navigation launch exited; inspect launch.log")
        if integrate and time.monotonic() - self.last_command < 0.3:
            self.x += 0.05 * (
                math.cos(self.yaw) * self.command.linear.x
                - math.sin(self.yaw) * self.command.linear.y
            )
            self.y += 0.05 * (
                math.sin(self.yaw) * self.command.linear.x
                + math.cos(self.yaw) * self.command.linear.y
            )
            self.yaw += 0.05 * self.command.angular.z
        stamp = self.get_clock().now().to_msg()
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = "odom", "base_link"
        tf.header.stamp = stamp
        tf.transform.translation.x, tf.transform.translation.y = self.x, self.y
        tf.transform.rotation.z, tf.transform.rotation.w = (
            math.sin(self.yaw / 2),
            math.cos(self.yaw / 2),
        )
        self.dynamic.sendTransform(tf)
        # Delay odometry delivery one tick relative to TF to exercise timestamp lookup.
        msg = Odometry()
        msg.header.frame_id, msg.child_frame_id = "odom", "base_link"
        msg.header.stamp = stamp
        msg.pose.pose.position.x, msg.pose.pose.position.y = self.x, self.y
        msg.pose.pose.orientation = tf.transform.rotation
        msg.twist.twist = self.command if integrate else Twist()
        self.odom.publish(msg)
        self.status.publish(String(data=json.dumps({"usable": self.usable})))
        sensor = Range()
        sensor.header.frame_id, sensor.header.stamp = "tof_link", stamp
        sensor.field_of_view, sensor.min_range, sensor.max_range = 0.349066, 0.05, 8.0
        sensor.range = self.distance
        self.ranges.publish(sensor)
        self.clouds.publish(
            create_cloud_xyz32(
                Header(frame_id="map", stamp=stamp),
                [[1.2, 0.6, 0.2], [1.22, 0.6, 0.2], [1.24, 0.6, 0.2], [1.8, 0.0, 0.2]],
            )
        )
        rclpy.spin_once(self, timeout_sec=0.01)
        time.sleep(0.04)


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "64":
        raise SystemExit("Use ROS_DOMAIN_ID=64 to isolate this synthetic test from the robot/demo.")
    output = Path("artifacts/check-sensor-navigation")
    output.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = Fixture()
    log = (output / "launch.log").open("w")
    process = subprocess.Popen(
        [
            "ros2",
            "launch",
            "robomaster_navigation",
            "sensor_navigation.launch.py",
            "use_sim_time:=false",
            "tof_mapping:=" + os.environ.get("ROBOMASTER_TEST_TOF_MAPPING", "false"),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    node.process = process
    report = {"fixture": "synthetic sensors; no Gazebo/real robot", "passed": False}
    try:
        if node.initialization_delay:
            node.usable = False
            start = time.monotonic()
            while time.monotonic() - start < node.initialization_delay:
                node.tick()
            report["initialization_delay_s"] = node.initialization_delay
            report["states_before_localization"] = node.lifecycle_states()
            assert report["states_before_localization"] == ["unconfigured"] * 4
            node.static.sendTransform(node.map_transform)
            node.usable = True
        start = time.monotonic()
        while time.monotonic() - start < 10:
            node.tick()
        # Simulate an already surveyed 1.6 x 1.2 m area, using actual mapper inputs.
        for yi in range(-5, 6):
            for xi in range(-7, 8):
                node.x, node.y = xi * 0.1, yi * 0.1
                node.tick()
                node.tick()
        node.x = node.y = 0.0
        for _ in range(60):
            node.tick()
        report["states_after_localization"] = node.lifecycle_states()
        assert report["states_after_localization"] == ["active"] * 4
        assert node.grid is not None, "no occupancy map"
        report["free_cells"] = sum(v == 0 for v in node.grid.data)
        report["occupied_cells"] = sum(v == 100 for v in node.grid.data)
        report["unknown_cells"] = sum(v == -1 for v in node.grid.data)
        assert all(report[k] > 0 for k in ("free_cells", "occupied_cells", "unknown_cells"))
        assert node.client.wait_for_server(timeout_sec=10), "NavigateToPose unavailable"
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.pose.position.x = 0.5
        goal.pose.pose.orientation.w = 1.0
        future = node.client.send_goal_async(goal)
        deadline = time.monotonic() + 10
        while not future.done() and time.monotonic() < deadline:
            node.tick()
        handle = future.result()
        assert handle.accepted, "goal rejected"
        result = handle.get_result_async()
        deadline = time.monotonic() + 65
        while not result.done() and time.monotonic() < deadline:
            node.tick(integrate=True)
        report.update(x=node.x, y=node.y, guard=node.guard)
        assert result.done(), "navigation timeout: " + node.guard
        report["action_status"] = result.result().status
        assert result.result().status == 4, f"goal failed: {result.result()}"
        assert abs(node.x - 0.5) < 0.2, "robot did not reach goal"
        # Unknown-space goals must fail; no recovery may drive blindly into them.
        unknown = NavigateToPose.Goal()
        unknown.pose.header.frame_id = "map"
        unknown.pose.pose.position.x = 2.5
        unknown.pose.pose.orientation.w = 1.0
        unknown_sent = node.client.send_goal_async(unknown)
        deadline = time.monotonic() + 10
        while not unknown_sent.done() and time.monotonic() < deadline:
            node.tick(integrate=True)
        unknown_handle = unknown_sent.result()
        assert unknown_handle.accepted
        unknown_result = unknown_handle.get_result_async()
        deadline = time.monotonic() + 15
        while not unknown_result.done() and time.monotonic() < deadline:
            node.tick(integrate=True)
        assert unknown_result.done(), "unknown goal did not terminate"
        report["unknown_goal_status"] = unknown_result.result().status
        assert unknown_result.result().status == 6, "unknown goal must be aborted"
        # Direct guard checks via DDS, no active goal. Commands must become zero.
        commands = node.create_publisher(Twist, "/navigation/cmd_vel", 10)
        for label, distance, usable in [("close_tof", 0.2, True), ("lost_visual", 3.0, False)]:
            node.distance, node.usable = distance, usable
            command = Twist()
            command.linear.x = 0.1
            for _ in range(20):
                commands.publish(command)
                node.tick()
            assert node.command.linear.x == 0.0, label + " did not stop"
            report[label] = node.guard
        node.usable, node.distance = True, 3.0
        # A public goal must be canceled on localization loss, and subsequent
        # goals rejected until localization becomes usable again.
        for _ in range(20):
            node.tick()
        recovery_goal = NavigateToPose.Goal()
        recovery_goal.pose.header.frame_id = "map"
        recovery_goal.pose.pose.position.x = -0.5
        recovery_goal.pose.pose.orientation.w = 1.0
        pending = node.client.send_goal_async(recovery_goal)
        deadline = time.monotonic() + 10
        while not pending.done() and time.monotonic() < deadline:
            node.tick()
        moving_handle = pending.result()
        assert moving_handle.accepted, "fresh known-space goal rejected"
        moving_result = moving_handle.get_result_async()
        node.usable = False
        deadline = time.monotonic() + 15
        while not moving_result.done() and time.monotonic() < deadline:
            node.tick()
        assert moving_result.done(), "active goal not stopped after lost localization"
        report["lost_active_goal_status"] = moving_result.result().status
        assert moving_result.result().status == 6, "active goal must abort on lost localization"
        for _ in range(10):
            node.tick()
        rejected = node.client.send_goal_async(recovery_goal)
        deadline = time.monotonic() + 5
        while not rejected.done() and time.monotonic() < deadline:
            node.tick()
        assert rejected.done() and not rejected.result().accepted, (
            "goal accepted while localization lost"
        )
        report["lost_new_goal_rejected"] = True
        node.usable = True
        for _ in range(20):
            node.tick()
        save = node.create_client(Trigger, "/obstacles/save_map")
        assert save.wait_for_service(timeout_sec=3)
        saved = save.call_async(Trigger.Request())
        for _ in range(60):
            node.tick()
            if saved.done():
                break
        assert saved.done() and saved.result().success, "map export failed"
        report["map_file"] = saved.result().message
        report["passed"] = True
    finally:
        try:
            group = Path("/proc/self/cgroup").read_text().strip().split(":")[-1]
            cgroup = Path("/sys/fs/cgroup") / group.lstrip("/")
            report["resources"] = {
                name: (cgroup / name).read_text().strip()
                for name in ("memory.peak", "memory.max", "cpu.max")
            }
        except OSError:
            pass
        report["wall_s"] = time.monotonic() - start
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        log.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

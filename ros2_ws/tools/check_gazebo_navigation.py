#!/usr/bin/env python3
"""Sensor-only navigation integration with actual Gazebo RGB and stella.
Owns and cleans all launch children. Never subscribes to ground truth or internal rays.
"""

import json
import math
import os
import signal
import subprocess
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger


class Check(Node):
    def __init__(self):
        super().__init__("check_gazebo_sensor_navigation")
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.localization = {}
        self.bootstrap = ""
        self.guard = ""
        self.guard_reasons = Counter()
        self.commands = deque(maxlen=3000)
        self.create_subscription(
            Twist, "/navigation/cmd_vel", lambda msg: self.record_command("nav", msg), 10
        )
        self.create_subscription(
            Twist, "/cmd_vel", lambda msg: self.record_command("output", msg), 10
        )
        self.map = None
        self.odom = None
        self.create_subscription(String, "/localization/status", self.status, qos)
        self.create_subscription(String, "/simulation/bootstrap_status", self.boot, qos)
        self.create_subscription(String, "/navigation/guard_status", self.gate, 10)
        self.create_subscription(OccupancyGrid, "/obstacles/map", self.grid, qos)
        self.create_subscription(Odometry, "/odom", self.position, 10)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")

    def status(self, msg):
        self.localization = json.loads(msg.data)

    def boot(self, msg):
        self.bootstrap = msg.data

    def gate(self, msg):
        self.guard = msg.data
        self.guard_reasons[msg.data] += 1

    def record_command(self, source, msg):
        self.commands.append([time.monotonic(), source, msg.linear.x, msg.linear.y, msg.angular.z])

    def grid(self, msg):
        self.map = msg

    def position(self, msg):
        self.odom = msg

    def spin(self):
        rclpy.spin_once(self, timeout_sec=0.05)


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "65":
        raise SystemExit("Use isolated ROS_DOMAIN_ID=65")
    root = Path(__file__).resolve().parents[2]
    output = root / "artifacts/check-gazebo-navigation"
    output.mkdir(parents=True, exist_ok=True)
    os.environ["GZ_PARTITION"] = "sensor_nav_" + str(os.getpid())
    rclpy.init()
    node = Check()
    log = (output / "launch.log").open("w")
    process = subprocess.Popen(
        [
            "ros2",
            "launch",
            "robomaster_navigation",
            "demo.launch.py",
            "navigation:=true",
            "camera_map:=false",
            "vslam:=true",
            "metric:=true",
            "bootstrap:=true",
            "gui:=false",
            "rviz:=false",
            "vocab:=" + str(root / "ros2_ws/assets/orb_vocab.fbow"),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    report = {"fixture": "Gazebo RGB + stella + ToF scalar + IMU + wheel odometry", "passed": False}
    start = time.monotonic()
    try:
        while time.monotonic() - start < 500:
            node.spin()
            if process.poll() is not None:
                raise RuntimeError("demo exited")
            if node.bootstrap.startswith("failed"):
                raise RuntimeError(node.bootstrap)
            if node.bootstrap == "done" and node.localization.get("usable") and node.odom:
                break
        else:
            raise RuntimeError("bootstrap/localization timeout: " + json.dumps(node.localization))
        report["bootstrap"] = node.bootstrap
        report["localization_before"] = node.localization
        # Survey a straight corridor, slowly, with live visual localization.
        target = NavigateToPose.Goal()
        target.pose.header.frame_id = "odom"
        target.pose.pose = node.odom.pose.pose
        target.pose.pose.orientation.x = target.pose.pose.orientation.y = 0.0
        initial = node.odom.pose.pose.position
        initial_xy = initial.x, initial.y
        # Keep the requested target at the start of the corridor, mapped while stopped.
        for _ in range(40):
            node.spin()
        # Multiple adjacent passes survey clearance for the full footprint. A single
        # exact-width trace cannot safely support controller steering corrections.
        for vx, vy, distance in [
            (-0.10, 0.0, 0.45),
            (0.0, 0.10, 0.15),
            (0.10, 0.0, 0.45),
            (0.0, -0.10, 0.30),
            (-0.10, 0.0, 0.45),
            (0.0, 0.10, 0.15),
        ]:
            segment_start = node.odom.pose.pose.position
            origin = segment_start.x, segment_start.y
            deadline = time.monotonic() + 70
            moving = Twist()
            moving.linear.x, moving.linear.y = vx, vy
            while time.monotonic() < deadline:
                node.spin()
                if not node.localization.get("usable"):
                    node.pub.publish(Twist())
                    raise RuntimeError(
                        "localization lost during survey: " + json.dumps(node.localization)
                    )
                node.pub.publish(moving)
                p = node.odom.pose.pose.position
                if math.hypot(p.x - origin[0], p.y - origin[1]) >= distance:
                    break
            else:
                raise RuntimeError("survey segment did not complete")
            node.pub.publish(Twist())
        for _ in range(40):
            node.pub.publish(Twist())
            node.spin()
        report["survey_distance_m"] = math.hypot(p.x - initial_xy[0], p.y - initial_xy[1])
        report["map_counts"] = {str(v): node.map.data.count(v) for v in (-1, 0, 100)}
        assert node.client.wait_for_server(timeout_sec=10)
        sent = node.client.send_goal_async(target)
        deadline = time.monotonic() + 10
        while not sent.done() and time.monotonic() < deadline:
            node.spin()
        handle = sent.result()
        assert handle.accepted, "goal rejected"
        result = handle.get_result_async()
        deadline = time.monotonic() + 120
        while not result.done() and time.monotonic() < deadline:
            node.spin()
        if not result.done():
            handle.cancel_goal_async()
            raise RuntimeError("navigation timeout: " + node.guard)
        report["action_status"] = result.result().status
        report["guard"] = node.guard
        final = node.odom.pose.pose.position
        report["goal_error_m"] = math.hypot(final.x - initial_xy[0], final.y - initial_xy[1])
        report["localization_after"] = node.localization
        assert result.result().status == 4, (
            "Nav2 failed: " + str(result.result()) + " guard=" + node.guard
        )
        assert report["goal_error_m"] < 0.2, "goal error too large"
        save = node.create_client(Trigger, "/obstacles/save_map")
        assert save.wait_for_service(timeout_sec=3)
        saved = save.call_async(Trigger.Request())
        deadline = time.monotonic() + 10
        while not saved.done() and time.monotonic() < deadline:
            node.spin()
        assert saved.done() and saved.result().success, "map export failed"
        report["map_file"] = saved.result().message
        report["passed"] = True
    finally:
        if rclpy.ok():
            node.pub.publish(Twist())
        if node.map is not None:
            np.save(
                output / "grid.npy",
                np.asarray(node.map.data, dtype=np.int8).reshape(
                    node.map.info.height, node.map.info.width
                ),
            )
            report["grid_origin"] = [
                node.map.info.origin.position.x,
                node.map.info.origin.position.y,
            ]
            report["resolution"] = node.map.info.resolution
        if node.odom is not None:
            p = node.odom.pose.pose.position
            report["last_odom_xy"] = [p.x, p.y]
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
        report["last_localization"] = node.localization
        report["last_guard"] = node.guard
        report["guard_reasons"] = dict(node.guard_reasons)
        (output / "commands.json").write_text(json.dumps(list(node.commands)) + "\n")
        report["bootstrap"] = node.bootstrap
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

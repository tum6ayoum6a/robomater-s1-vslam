#!/usr/bin/env python3
"""Bounded, isolated Gazebo-only check of floor mapping across new viewing directions."""

import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
from check_camera_navigation import Check
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from scipy.spatial.transform import Rotation


def yaw(odom):
    q = odom.pose.pose.orientation
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "66":
        raise SystemExit("Requires isolated ROS_DOMAIN_ID=66; never use on hardware")
    root = Path(__file__).resolve().parents[2]
    front_only = os.environ.get("ROBOMASTER_FLOOR_FRONT_ONLY") == "true"
    output = root / ("artifacts/check-floor-front" if front_only else "artifacts/check-floor-turns")
    output.mkdir(parents=True, exist_ok=True)
    os.environ["GZ_PARTITION"] = "floor_turns_" + str(os.getpid())
    rclpy.init()
    node = Check(output)
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String

    node.create_subscription(
        String,
        "/navigation/startup_status",
        lambda m: node.state.update(navigation_startup=m.data),
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    poses = []
    node.create_subscription(
        PoseWithCovarianceStamped,
        "/localization/visual_pose_raw_metric",
        lambda m: poses.append(m),
        10,
    )
    log = (output / "launch.log").open("w")
    process = subprocess.Popen(
        [
            "ros2",
            "launch",
            "robomaster_navigation",
            "demo.launch.py",
            "navigation:=true",
            "metric:=true",
            "vslam:=true",
            "bootstrap:=true",
            "gui:=false",
            "rviz:=false",
            "vocab:=" + str(root / "ros2_ws/assets/orb_vocab.fbow"),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    node.process = process
    report = {"stages": [], "passed": False}

    def coast(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            node.pub.publish(Twist())
            node.spin()

    def snapshot(name):
        coast(5)
        node.dump(name)
        stage = {
            "name": name,
            "floor": node.state.get("floor"),
            "localization": node.state.get("localization"),
            "odom_yaw": yaw(node.odom),
        }
        report["stages"].append(stage)
        if poses:
            p = poses[-1].pose.pose
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(
                [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
            ).as_matrix()
            matrix[:3, 3] = [p.position.x, p.position.y, p.position.z]
            np.save(output / (name + "-raw-base.npy"), matrix)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    try:
        node.wait(
            lambda: (
                node.state.get("bootstrap") == "done"
                and node.state.get("localization", {}).get("usable")
            ),
            360,
        )
        snapshot("initial")
        for index, target in enumerate([] if front_only else [-0.7, -1.4]):
            end = time.monotonic() + 90
            while (
                abs(
                    math.atan2(math.sin(target - yaw(node.odom)), math.cos(target - yaw(node.odom)))
                )
                > 0.025
            ):
                node.spin()
                error = math.atan2(
                    math.sin(target - yaw(node.odom)), math.cos(target - yaw(node.odom))
                )
                cmd = Twist()
                cmd.angular.z = max(-0.25, min(0.25, error))
                node.pub.publish(cmd)
                if time.monotonic() > end:
                    raise RuntimeError("turn timeout")
            snapshot("turn-" + str(index + 1))
        start = node.odom.header.stamp.sec + node.odom.header.stamp.nanosec * 1e-9
        end = time.monotonic() + 120
        while node.odom.header.stamp.sec + node.odom.header.stamp.nanosec * 1e-9 - start < 6:
            cmd = Twist()
            if front_only:
                cmd.linear.y = 0.08
            else:
                cmd.linear.x = 0.08
            node.pub.publish(cmd)
            node.spin()
            if time.monotonic() > end:
                raise RuntimeError("translation timeout")
        if front_only:
            node.wait(
                lambda: (
                    node.state.get("floor", {}).get("state") == "ready"
                    and node.state.get("floor", {}).get("confirmed_camera_cells", 0) > 50
                    and node.state.get("navigation_startup")
                    == "Nav2 active after localization readiness"
                ),
                40,
            )
        snapshot("new-view-after-translation")
        report["navigation_startup"] = node.state.get("navigation_startup")
        report["completed"] = True
        report["passed"] = front_only
        # The turning mode is diagnostic: completion does not imply floor coverage.
        report["camera_confirmed_cells"] = node.state.get("floor", {}).get(
            "confirmed_camera_cells", 0
        )
    finally:
        if rclpy.ok():
            node.pub.publish(Twist())
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        log.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "floor": [(s["name"], s["floor"]) for s in report["stages"]],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

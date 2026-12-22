#!/usr/bin/env python3
"""Isolated physical EKF benchmark; ground truth is subscribed for scoring only."""

import copy
import json
import math
import os
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / os.environ.get("ROBOMASTER_EKF_OUTPUT", "ekf-check")


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "71":
        raise SystemExit("Requires isolated ROS_DOMAIN_ID=71")
    corner = os.environ.get("ROBOMASTER_EKF_CORNER") == "true"
    slip_test = os.environ.get("ROBOMASTER_EKF_SLIP") == "true"
    stop_on_slip = os.environ.get("ROBOMASTER_EKF_STOP") == "true"
    sys.path.insert(0, str(ROOT / "ros2_ws/src/robomaster_navigation/scripts"))
    from wheel_slip import WheelSlipMonitor

    monitor = WheelSlipMonitor()
    gyro_latest = [-math.inf, 0.0]
    slip_events = []
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scenario.json").write_text(
        json.dumps(
            dict(
                corner=corner,
                reject_wheel_measurements=slip_test,
                stop_on_slip=stop_on_slip,
                baseline_gyro_variance=0.0004,
                candidate_gyro_variance=0.000025 if corner and not slip_test else 0.0004,
                candidate_acceleration_fused=corner or slip_test,
                imu_noise_model="none (production simulator model)",
                truth_used_for="offline scoring and simulation phase timing only",
            ),
            indent=2,
        )
    )
    os.environ["GZ_PARTITION"] = f"ekf_check_{os.getpid()}"
    ET.register_namespace("gz", "http://gazebosim.org/schema")
    tree = ET.parse(ROOT / "ros2_ws/src/robomaster_sim/worlds/room.sdf")
    world = tree.find("world")
    for element in list(world):
        if (
            element.tag in ("include", "light", "scene")
            or (element.tag == "model" and element.get("name") != "floor")
            or (element.tag == "plugin" and "Sensors" in element.get("name", ""))
        ):
            world.remove(element)
    robot = ET.parse(ROOT / "ros2_ws/src/robomaster_description/models/robomaster/model.sdf").find(
        "model"
    )
    ET.SubElement(robot, "pose").text = "0 0 0.115 0 0 0"
    for link in robot.findall("link"):
        for sensor in link.findall("sensor"):
            if sensor.get("type") != "imu":
                link.remove(sensor)
    world.append(robot)
    wall = ET.SubElement(world, "model", name="test_wall")
    ET.SubElement(wall, "static").text = "true"
    ET.SubElement(wall, "pose").text = "0.85 0.25 0.5 0 0 0" if corner else "0.85 0 0.5 0 0 0"
    collision = ET.SubElement(
        ET.SubElement(wall, "link", name="link"), "collision", name="collision"
    )
    ET.SubElement(ET.SubElement(ET.SubElement(collision, "geometry"), "box"), "size").text = (
        "0.1 0.5 1" if corner else "0.1 4 1"
    )
    scene = OUT / "world.sdf"
    tree.write(scene, encoding="unicode")
    assert scene.read_text().count('gz:expressed_in="base_link"') == 4
    bridge = yaml.safe_load(
        (ROOT / "ros2_ws/src/robomaster_sim/config/bridge_localization.yaml").read_text()
    )
    bridge = [
        b
        for b in bridge
        if b["ros_topic_name"]
        in ("/clock", "/sim/cmd_vel", "/wheel/odometry", "/ground_truth/odom", "/imu/data")
    ]
    (OUT / "bridge.yaml").write_text(yaml.safe_dump(bridge))
    rclpy.init()
    node = Node("ekf_benchmark")
    data = {}
    latest = {}

    def odom(key, msg):
        p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        row = [t, p.x, p.y, yaw, v.linear.x, v.linear.y, v.angular.z]
        data.setdefault(key, []).append(row)
        latest[key] = row

    for key, topic in [
        ("truth", "/ground_truth/odom"),
        ("wheel", "/wheel/odometry"),
        ("baseline", "/check/baseline"),
        ("candidate", "/check/candidate"),
    ]:
        node.create_subscription(
            Odometry, topic, lambda m, k=key: odom(k, m), qos_profile_sensor_data
        )

    def imu(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        data.setdefault("imu", []).append(
            [
                t,
                msg.angular_velocity.z,
                msg.linear_acceleration.x,
                msg.linear_acceleration.y,
                msg.linear_acceleration.z,
            ]
        )

    node.create_subscription(Imu, "/imu/data", imu, qos_profile_sensor_data)
    pub = node.create_publisher(Twist, "/sim/cmd_vel", 10)
    processes = []
    log = (OUT / "launch.log").open("w")

    def launch(args):
        processes.append(
            subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        )

    candidate_pub = node.create_publisher(Imu, "/check/imu_candidate", 10)

    candidate_wheel_pub = node.create_publisher(Odometry, "/check/wheel_candidate", 10)

    def candidate_wheel(msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        v = msg.twist.twist
        before = monitor.slipping
        blocked = monitor.update(t, v.linear.x, v.linear.y, v.angular.z, *gyro_latest)
        if before != blocked:
            slip_events.append(dict(stamp=t, slipping=blocked, discrepancy=monitor.discrepancy))
        if not blocked:
            candidate_wheel_pub.publish(msg)

    node.create_subscription(
        Odometry, "/localization/wheel_input", candidate_wheel, qos_profile_sensor_data
    )

    def candidate_imu(msg):
        gyro_latest[:] = [
            msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            msg.angular_velocity.z,
        ]
        out = copy.deepcopy(msg)
        for index in (0, 4, 8):
            out.angular_velocity_covariance[index] = 0.000025
        candidate_pub.publish(out)

    node.create_subscription(Imu, "/localization/imu_input", candidate_imu, qos_profile_sensor_data)
    phases = []
    try:
        launch(["gz", "sim", "-r", "-s", str(scene)])
        launch(
            [
                "ros2",
                "run",
                "ros_gz_bridge",
                "parameter_bridge",
                "--ros-args",
                "-p",
                "config_file:=" + str(OUT / "bridge.yaml"),
            ]
        )
        launch(
            [
                "python3",
                str(ROOT / "ros2_ws/src/robomaster_navigation/scripts/localization_inputs.py"),
                "--ros-args",
                "-p",
                "use_sim_time:=true",
                "-p",
                "wheel_slip_enabled:=false",
            ]
        )
        base = yaml.safe_load(
            (ROOT / "ros2_ws/src/robomaster_navigation/config/local_ekf.yaml").read_text()
        )["ekf_local"]["ros__parameters"]
        for name in ("baseline", "candidate"):
            config = dict(base, publish_tf=False)
            if name == "candidate":
                if slip_test:
                    config["odom0"] = "/check/wheel_candidate"
                elif corner:
                    config["imu0"] = "/check/imu_candidate"
                else:
                    # Controlled comparison: remove accelerometer fusion, retain gyro.
                    config["imu0_config"] = [False] * 11 + [True] + [False] * 3
            path = OUT / f"{name}.yaml"
            path.write_text(yaml.safe_dump({"/**": {"ros__parameters": config}}))
            launch(
                [
                    "ros2",
                    "run",
                    "robot_localization",
                    "ekf_node",
                    "--ros-args",
                    "-r",
                    "__node:=ekf_" + name,
                    "--params-file",
                    str(path),
                    "-r",
                    "odometry/filtered:=/check/" + name,
                ]
            )
        deadline = time.monotonic() + 40
        while not all(k in latest for k in ("truth", "baseline", "candidate")):
            rclpy.spin_once(node, timeout_sec=0.05)
            if time.monotonic() > deadline:
                raise RuntimeError("Missing odometry inputs/outputs")
        schedule = [
            ("stationary", 4, 0, 0, 0),
            ("forward", 5, 0.06, 0, 0),
            ("back", 5, -0.06, 0, 0),
            ("left", 5, 0, 0.06, 0),
            ("right", 5, 0, -0.06, 0),
            ("turn_left", 5, 0, 0, 0.15),
            ("turn_right", 5, 0, 0, -0.15),
            ("diagonal", 4, 0.04, 0.04, 0),
            ("diagonal_back", 4, -0.04, -0.04, 0),
            ("wall_push", 16, 0.08, 0, 0),
            ("stop", 4, 0, 0, 0),
        ]
        for name, duration, vx, vy, wz in schedule:
            start = latest["truth"][0]
            phases.append(dict(name=name, start=start, end=start + duration, command=[vx, vy, wz]))
            print(name, flush=True)
            deadline = time.monotonic() + duration * 3 + 10
            halted = False
            while latest["truth"][0] - start < duration:
                msg = Twist()
                msg.linear.x = float(vx)
                msg.linear.y = float(vy)
                msg.angular.z = float(wz)
                halted = halted or (stop_on_slip and monitor.slipping)
                if halted:
                    msg = Twist()
                pub.publish(msg)
                rclpy.spin_once(node, timeout_sec=0.01)
                if time.monotonic() > deadline:
                    raise RuntimeError("Simulation stalled")
            pub.publish(Twist())
        (OUT / "slip-events.json").write_text(json.dumps(slip_events, indent=2))
        (OUT / "phases.json").write_text(json.dumps(phases, indent=2))
    finally:
        pub.publish(Twist())
        np.savez_compressed(OUT / "samples.npz", **{k: np.asarray(v) for k, v in data.items()})
        for p in processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)
        for p in processes:
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        log.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

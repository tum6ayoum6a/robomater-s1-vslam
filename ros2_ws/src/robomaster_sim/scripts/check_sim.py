#!/usr/bin/env python3
"""Exercise Gazebo through ROS; verify physical motion, sensors, turret and watchdog."""

import argparse
import json
import math
import struct
import time
import zlib
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, Range
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformListener


def save_png(image, path):
    assert image.encoding in ("rgb8", "bgr8"), image.encoding
    data = bytes(image.data)
    rows = []
    for y in range(image.height):
        row = data[y * image.step : y * image.step + image.width * 3]
        if image.encoding == "bgr8":
            row = b"".join(row[i : i + 3][::-1] for i in range(0, len(row), 3))
        rows.append(b"\0" + row)

    def chunk(tag, payload):
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload))
        )

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", image.width, image.height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )


class Check(Node):
    def __init__(self):
        super().__init__("check_robomaster_sim")
        self.latest = {}
        self.counts = {}
        for name, kind in [
            ("odom", Odometry),
            ("ground_truth/odom", Odometry),
            ("imu/data", Imu),
            ("camera/image_raw", Image),
            ("camera/camera_info", CameraInfo),
            ("joint_states", JointState),
            ("tof/range", Range),
        ]:
            self.create_subscription(
                kind, "/" + name, lambda m, n=name: self.receive(n, m), qos_profile_sensor_data
            )
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.gimbal = self.create_publisher(Vector3, "/gimbal/command", 10)
        self.mode = self.create_publisher(String, "/robot/mode", 10)
        self.center = self.create_publisher(Empty, "/gimbal/recenter", 10)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)

    def receive(self, name, message):
        self.latest[name] = message
        self.counts[name] = self.counts.get(name, 0) + 1

    def wait(self, condition, timeout=30):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if condition():
                return
        raise AssertionError("Timed out; received: " + str(self.counts))

    def wait_seconds(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def sim_seconds(self):
        stamp = self.latest["odom"].header.stamp
        return stamp.sec + stamp.nanosec * 1e-9

    def wait_sim(self, seconds):
        start = self.sim_seconds()
        self.wait(lambda: self.sim_seconds() - start >= seconds, timeout=seconds * 40 + 10)

    def drive(self, x=0.0, y=0.0, z=0.0, seconds=2):
        command = Twist()
        command.linear.x = x
        command.linear.y = y
        command.angular.z = z
        start = self.sim_seconds()
        deadline = time.monotonic() + seconds * 40 + 10
        while self.sim_seconds() - start < seconds:
            if time.monotonic() > deadline:
                raise AssertionError("Physics stalled during motion test")
            self.cmd.publish(command)
            self.wait_seconds(0.07)
        self.cmd.publish(Twist())
        self.wait_sim(0.6)

    def gt(self):
        pose = self.latest["ground_truth/odom"].pose.pose
        p = pose.position
        q = pose.orientation
        return p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/simulation")
    args = parser.parse_args()
    rclpy.init()
    node = Check()
    report = {}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    try:
        node.wait(lambda: len(node.latest) == 7, timeout=90)
        node.wait_seconds(1)
        image = node.latest["camera/image_raw"]
        assert (image.width, image.height) == (640, 480)
        assert image.header.frame_id == "camera_optical_frame", image.header.frame_id
        assert len(set(image.data[:: max(1, len(image.data) // 1000)])) > 12, "Camera has no detail"
        save_png(image, output / "camera.png")
        info = node.latest["camera/camera_info"]
        assert info.k[0] > 100 and info.width == 640
        assert info.header.frame_id == "camera_optical_frame", info.header.frame_id
        imu = node.latest["imu/data"]
        assert 8 < abs(imu.linear_acceleration.z) < 12, "IMU gravity mismatch"
        tof = node.latest["tof/range"]
        assert math.isfinite(tof.range) and 0.05 < tof.range < 8, "No ToF return"
        assert tof.header.frame_id == "tof_link"
        assert 0.8 < tof.range < 1.1, f"Unexpected initial ToF geometry: {tof.range}"
        report["tof"] = {
            "initial_range_m": float(tof.range),
            "field_of_view_rad": float(tof.field_of_view),
        }
        assert abs(tof.field_of_view - math.radians(20)) < 1e-5
        node.wait(
            lambda: node.buffer.can_transform(
                "base_link", "camera_optical_frame", rclpy.time.Time()
            )
        )
        for name, kwargs, axis, threshold in [
            ("forward", {"x": 0.15}, 0, 0.15),
            ("lateral", {"y": 0.15}, 1, 0.15),
            ("rotation", {"z": 0.3}, 2, 0.3),
        ]:
            before = node.gt()
            node.drive(**kwargs)
            after = node.gt()
            delta = after[axis] - before[axis]
            report[name] = {"before": before, "after": after, "delta": delta}
            if name == "forward":
                node.wait_seconds(0.5)
                new_range = node.latest["tof/range"].range
                measured_approach = tof.range - new_range
                report["tof"]["after_forward_m"] = float(new_range)
                report["tof"]["approach_m"] = float(measured_approach)
                assert abs(measured_approach - delta) < 0.08, "ToF does not track physical approach"
            assert delta > threshold, f"{name}: physical model did not move enough: {delta}"
        pulse = Twist()
        pulse.linear.x = 0.2
        node.cmd.publish(pulse)
        node.wait_sim(0.8)
        before = node.gt()
        node.wait_sim(0.7)
        after = node.gt()
        drift = math.hypot(after[0] - before[0], after[1] - before[1])
        report["watchdog_drift_m"] = drift
        assert drift < 0.035, f"Watchdog drift: {drift}"
        node.mode.publish(String(data="free"))
        node.wait_seconds(0.2)
        node.gimbal.publish(Vector3(y=0.1, z=0.3))
        node.wait_sim(2)
        joints = dict(zip(node.latest["joint_states"].name, node.latest["joint_states"].position))
        report["gimbal"] = joints
        assert (
            abs(joints["gimbal_yaw_link_joint"] - 0.3) < 0.08
            and abs(joints["gimbal_pitch_link_joint"] - 0.1) < 0.08
        )
        node.center.publish(Empty())
        node.mode.publish(String(data="chassis_lead"))
        node.wait_sim(2)
        joints = dict(zip(node.latest["joint_states"].name, node.latest["joint_states"].position))
        assert (
            abs(joints["gimbal_yaw_link_joint"]) < 0.08
            and abs(joints["gimbal_pitch_link_joint"]) < 0.08
        )
        report["topics"] = node.counts
        report["passed"] = True
        print(json.dumps(report, indent=2))
    finally:
        node.cmd.publish(Twist())
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

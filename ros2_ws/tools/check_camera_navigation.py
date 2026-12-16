#!/usr/bin/env python3
"""Bounded Gazebo camera-map/Nav2 acceptance test; never used on hardware."""

import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener


class Check(Node):
    def __init__(self, output):
        super().__init__("check_camera_navigation")
        self.output = output
        self.state = {}
        self.video = None
        if os.environ.get("ROBOMASTER_RECORD_VIDEO") == "true":
            from ride_video import RideVideo

            self.video = RideVideo(output)
            from rclpy.clock import Clock, ClockType

            self.create_timer(
                0.2, lambda: self.video.frame(self), clock=Clock(clock_type=ClockType.STEADY_TIME)
            )
        self.inertial_samples = 0
        self.inertial_motion_samples = 0
        self.inertial_peak_acceleration = 0.0
        self.map = None
        self.odom = None
        self.trace = []
        self.images = {}
        self.cloud = None
        self.info = None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for key, topic in [
            ("localization", "/localization/status"),
            ("floor", "/perception/floor_status"),
            ("depth", "/perception/depth_status"),
        ]:
            self.create_subscription(
                String,
                topic,
                lambda m, k=key: self.state.update({k: json.loads(m.data)}),
                qos if key == "localization" else 10,
            )
        self.create_subscription(String, "/localization/inertial_status", self.inertial, 10)
        self.create_subscription(
            String,
            "/simulation/bootstrap_status",
            lambda m: self.state.update(bootstrap=m.data),
            qos,
        )
        self.create_subscription(
            String, "/navigation/guard_status", lambda m: self.state.update(guard=m.data), 10
        )
        self.create_subscription(
            OccupancyGrid, "/obstacles/map", lambda m: setattr(self, "map", m), qos
        )
        self.create_subscription(Odometry, "/odom", self.position, 10)
        self.create_subscription(
            CameraInfo,
            "/camera/camera_info",
            lambda m: setattr(self, "info", m),
            qos_profile_sensor_data,
        )
        self.create_subscription(
            PointCloud2,
            "/localization/landmarks_metric_raw",
            lambda m: setattr(self, "cloud", m),
            qos,
        )
        for key, topic in [
            ("rgb", "/camera/image_raw"),
            ("depth", "/perception/relative_depth"),
            ("floor", "/perception/floor_mask"),
        ]:
            self.create_subscription(
                Image, topic, lambda m, k=key: self.images.update({k: m}), qos_profile_sensor_data
            )
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.create_timer(1.0, self.progress)

    def inertial(self, msg):
        value = json.loads(msg.data)
        self.state["inertial"] = value
        if value.get("acceleration_fused"):
            self.inertial_samples += 1
            acceleration = float(np.linalg.norm(value["linear_acceleration_m_s2"][:2]))
            self.inertial_peak_acceleration = max(self.inertial_peak_acceleration, acceleration)
            if not value.get("stationary"):
                self.inertial_motion_samples += 1

    def progress(self):
        if os.environ.get("ROBOMASTER_TEST_RVIZ") == "true":
            log = self.output / "launch.log"
            if log.exists() and any(
                "[ERROR] [rviz2-" in line and "process has died" in line
                for line in log.read_text(errors="replace").splitlines()
            ):
                raise RuntimeError("RViz exited unexpectedly; inspect launch.log")
        if self.odom:
            p = self.odom.pose.pose.position
            self.state["test_odom_xy"] = [p.x, p.y]
        (self.output / "live.json").write_text(json.dumps(self.state, indent=2) + "\n")

    def position(self, m):
        self.odom = m
        p = m.pose.pose.position
        self.trace.append([p.x, p.y])

    def spin(self):
        rclpy.spin_once(self, timeout_sec=0.03)
        if getattr(self, "process", None) is not None and self.process.poll() is not None:
            raise RuntimeError("demo launch exited; inspect launch.log")

    def dump(self, name):
        (self.output / (name + ".json")).write_text(json.dumps(self.state, indent=2) + "\n")
        arrays = {}
        if self.map is not None:
            arrays["grid"] = np.array(self.map.data, dtype=np.int8).reshape(
                self.map.info.height, self.map.info.width
            )
        for key, m in self.images.items():
            arrays[key] = (
                np.frombuffer(m.data, dtype="<f4" if m.encoding == "32FC1" else np.uint8)
                .reshape(m.height, -1)
                .copy()
            )
        if self.cloud is not None:
            arrays["landmarks"] = read_points(self.cloud).copy()
        if self.info:
            arrays["k"] = np.array(self.info.k).reshape(3, 3)
        arrays["trace"] = np.array(self.trace)
        np.savez_compressed(self.output / (name + ".npz"), **arrays)
        try:
            t = self.tf.lookup_transform("map", "camera_optical_frame", Time()).transform
            (self.output / (name + "-camera.json")).write_text(str(t))
        except Exception:
            pass

    def wait(self, predicate, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.spin()
            if predicate():
                return
        raise RuntimeError("timeout: " + json.dumps(self.state))

    def waypoint(self, x, y):
        deadline = time.monotonic() + 90
        unavailable_since = None
        while time.monotonic() < deadline:
            self.spin()
            if not self.state.get("localization", {}).get("usable"):
                self.pub.publish(Twist())
                if unavailable_since is None:
                    unavailable_since = time.monotonic()
                if time.monotonic() - unavailable_since > 5:
                    raise RuntimeError("localization unavailable during survey")
                continue
            unavailable_since = None
            p = self.odom.pose.pose.position
            dx, dy = x - p.x, y - p.y
            distance = math.hypot(dx, dy)
            if distance < 0.015:
                self.pub.publish(Twist())
                return
            q = self.odom.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            command = Twist()
            speed = min(0.08, distance)
            command.linear.x = float(speed * (math.cos(yaw) * dx + math.sin(yaw) * dy) / distance)
            command.linear.y = float(speed * (-math.sin(yaw) * dx + math.cos(yaw) * dy) / distance)
            self.pub.publish(command)
        raise RuntimeError("survey waypoint timeout")


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "66":
        raise SystemExit("Use isolated ROS_DOMAIN_ID=66")
    root = Path(__file__).resolve().parents[2]
    output = root / "artifacts/check-camera-navigation"
    output.mkdir(parents=True, exist_ok=True)
    os.environ["GZ_PARTITION"] = "camera_nav_" + str(os.getpid())
    rclpy.init()
    node = Check(output)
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
            "rviz:=" + os.environ.get("ROBOMASTER_TEST_RVIZ", "false"),
            "vocab:=" + str(root / "ros2_ws/assets/orb_vocab.fbow"),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    node.process = process
    report = {
        "passed": False,
        "fixture": "Gazebo RGB, monocular stella, relative-depth camera floor, scalar ToF, wheel/IMU; no virtual scan",
    }
    start = time.monotonic()
    try:
        node.wait(
            lambda: (
                node.state.get("bootstrap") == "done"
                and node.state.get("localization", {}).get("usable")
                and node.odom is not None
            ),
            360,
        )
        node.dump("initialized")
        p = node.odom.pose.pose.position
        front, center = p.x, p.y
        rear, front = front - 0.9, front + 0.35
        waypoints = [
            (rear, center),
            (rear, center + 0.2),
            (front, center + 0.2),
            (front, center - 0.2),
            (rear, center - 0.2),
            (rear, center),
            # Start the automatic goal inside the wide surveyed front area,
            # rather than against the rear raster boundary of a narrow trace.
            (front - 0.2, center),
        ]
        report["survey_passes"] = []
        for attempt in range(3):
            before = node.state["localization"].get("map_revision")
            for index, (x, y) in enumerate(waypoints):
                node.state["test_stage"] = f"survey {attempt + 1}, waypoint {index + 1}"
                node.waypoint(x, y)
            until = time.monotonic() + 3
            node.wait(lambda: time.monotonic() >= until, 5)
            after = node.state["localization"].get("map_revision")
            confirmed = node.state.get("floor", {}).get("confirmed_camera_cells", 0)
            report["survey_passes"].append(
                {"revision_before": before, "revision_after": after, "confirmed_cells": confirmed}
            )
            if before == after and confirmed > 40:
                break
            # Revisions correctly clear history. Re-observe the same bounded
            # rectangle instead of waiting motionless for a second viewpoint.
        else:
            raise RuntimeError(
                "camera survey did not settle: " + json.dumps(report["survey_passes"])
            )
        refresh_deadline = time.monotonic() + 2.0
        node.wait(lambda: time.monotonic() >= refresh_deadline, 4)
        node.dump("camera-map-before-goal")
        report["camera_before_goal"] = node.state["floor"]
        # Select a footprint-clear, camera-surveyed goal ahead of every traversed pose.
        from scipy.ndimage import binary_erosion, distance_transform_edt, label

        grid = np.array(node.map.data).reshape(node.map.info.height, node.map.info.width)
        safe = binary_erosion(grid == 0, structure=np.ones((9, 9), bool))
        yy, xx = np.nonzero(safe)
        res = node.map.info.resolution
        o = node.map.info.origin.position
        xy = np.column_stack([o.x + (xx + 0.5) * res, o.y + (yy + 0.5) * res])
        trace = np.array(node.trace)
        transform = node.tf.lookup_transform("map", "odom", Time()).transform
        r = transform.rotation
        angle = math.atan2(2 * (r.w * r.z + r.x * r.y), 1 - 2 * (r.y * r.y + r.z * r.z))
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        report["map_from_odom_before_goal"] = {
            "translation_xy": [transform.translation.x, transform.translation.y],
            "yaw_rad": angle,
        }
        trace = trace @ rot.T + np.array([transform.translation.x, transform.translation.y])
        from scipy.spatial import cKDTree

        history = cKDTree(trace)
        distance = history.query(xy)[0]
        fy, fx = np.nonzero(grid == 0)
        free_xy = np.column_stack([o.x + (fx + 0.5) * res, o.y + (fy + 0.5) * res])
        report["camera_only_free_cells_before_goal"] = int((history.query(free_xy)[0] > 0.30).sum())
        report["body_corner_radius_m"] = math.hypot(0.20, 0.17)
        assert report["camera_only_free_cells_before_goal"] > 20
        p = node.tf.lookup_transform("map", "base_link", Time()).transform.translation
        delta = xy - np.array([p.x, p.y])
        q = node.tf.lookup_transform("map", "base_link", Time()).transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        ahead = delta @ np.array([math.cos(yaw), math.sin(yaw)])
        components, _ = label(distance_transform_edt(grid == 0) * res > 0.18)
        sy, sx = int((p.y - o.y) / res), int((p.x - o.x) / res)
        component = components[sy, sx]
        reachable = (components[yy, xx] == component) & (component != 0)
        candidate = np.flatnonzero(
            reachable & (distance > 0.30) & (ahead > 0.45) & (np.linalg.norm(delta, axis=1) < 1.9)
        )
        assert len(candidate), "no camera-mapped footprint-clear goal ahead of traversed area"
        lateral = np.abs(delta[:, 0] * math.sin(yaw) - delta[:, 1] * math.cos(yaw))
        chosen = candidate[
            np.argmin(np.linalg.norm(delta[candidate], axis=1) + 3 * lateral[candidate])
        ]
        target = xy[chosen]
        report["goal_map_xy"] = target.tolist()
        report["goal_distance_from_previous_body_centers_m"] = float(distance[chosen])
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.pose.position.x = float(target[0])
        goal.pose.pose.position.y = float(target[1])
        goal.pose.pose.orientation = q
        assert node.client.wait_for_server(timeout_sec=5)
        sent = node.client.send_goal_async(goal)
        node.wait(sent.done, 10)
        handle = sent.result()
        assert handle.accepted, "goal rejected"
        result = handle.get_result_async()
        node.wait(result.done, 100)
        report["action_status"] = result.result().status
        assert report["action_status"] == 4, "Nav2 failed: " + str(result.result())
        tf = node.tf.lookup_transform("map", "base_link", Time()).transform
        report["goal_error_m"] = math.hypot(
            tf.translation.x - target[0], tf.translation.y - target[1]
        )
        assert report["goal_error_m"] < 0.2, "goal error"
        report["navigation_displacement_m"] = math.hypot(
            tf.translation.x - p.x, tf.translation.y - p.y
        )
        assert report["navigation_displacement_m"] > 0.3
        q = tf.rotation
        angle = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        bx, by = np.meshgrid(np.linspace(-0.19, 0.19, 9), np.linspace(-0.16, 0.16, 8))
        body_xy = np.column_stack(
            [
                tf.translation.x + bx.ravel() * math.cos(angle) - by.ravel() * math.sin(angle),
                tf.translation.y + bx.ravel() * math.sin(angle) + by.ravel() * math.cos(angle),
            ]
        )
        cells = np.floor((body_xy - [o.x, o.y]) / res).astype(int)
        camera_only = (history.query(body_xy)[0] > 0.30) & (grid[cells[:, 1], cells[:, 0]] == 0)
        report["final_body_samples_in_camera_only_space"] = int(camera_only.sum())
        assert camera_only.any(), "robot did not enter previously camera-only space"
        node.dump("navigation-complete")
        save = node.create_client(Trigger, "/obstacles/save_map")
        assert save.wait_for_service(timeout_sec=3)
        saved = save.call_async(Trigger.Request())
        node.wait(saved.done, 10)
        assert saved.result().success, "map export failed"
        report["map_file"] = saved.result().message
        report["inertial"] = dict(
            acceleration_samples=node.inertial_samples,
            moving_acceleration_samples=node.inertial_motion_samples,
            peak_planar_acceleration_m_s2=node.inertial_peak_acceleration,
        )
        assert node.inertial_motion_samples > 10, "accelerometer not used during motion"
        assert node.inertial_peak_acceleration > 0.01, "no measured dynamic acceleration"
        report["passed"] = True
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        if rclpy.ok():
            node.pub.publish(Twist())
        node.dump("final")
        report["wall_s"] = time.monotonic() - start
        report["state"] = node.state
        try:
            group = Path("/proc/self/cgroup").read_text().strip().split(":")[-1]
            cgroup = Path("/sys/fs/cgroup") / group.lstrip("/")
            report["resources"] = {
                n: (cgroup / n).read_text().strip()
                for n in ("memory.peak", "memory.max", "cpu.max", "pids.peak", "pids.events")
                if (cgroup / n).is_file()
            }
        except OSError:
            pass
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
        if node.video:
            node.video.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Actual RGB/stella map stability, gyro-supported heading, and matched landmark IDs.
Ground truth is read only by this checker, never localization or map production.
"""

import json
import math
import os
import signal
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage


def wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def pose_matrix(pose):
    q, p = pose.orientation, pose.position
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    m[:3, 3] = [p.x, p.y, p.z]
    return m


def yaw(m):
    return math.atan2(m[1, 0], m[0, 0])


def planar(m):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("z", yaw(m)).as_matrix()
    result[:2, 3] = m[:2, 3]
    return result


def span_deg(values):
    return float(np.ptp(np.unwrap(values)) * 180 / math.pi) if len(values) > 1 else 0.0


def cloud_motion(first, last, key):
    ids, ia, ib = np.intersect1d(first["ids"], last["ids"], return_indices=True)
    a, b = first[key][ia], last[key][ib]
    if len(ids) < 30:
        return {"common_ids": len(ids), "observable": False}
    distances = np.linalg.norm(b - a, axis=1)
    keep = np.ones(len(a), dtype=bool)
    for _ in range(4):
        if np.count_nonzero(keep) < 20:
            break
        x, y = a[keep, :2], b[keep, :2]
        ca, cb = x.mean(axis=0), y.mean(axis=0)
        u, _, vt = np.linalg.svd((x - ca).T @ (y - cb))
        sign = np.diag([1.0, np.linalg.det(vt.T @ u.T)])
        rot = vt.T @ sign @ u.T
        trans = cb - rot @ ca
        residual = np.linalg.norm(b[:, :2] - (a[:, :2] @ rot.T + trans), axis=1)
        med = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - med))
        keep = residual <= max(0.03, med + 3 * 1.4826 * mad)
    return {
        "common_ids": len(ids),
        "observable": True,
        "median_displacement_m": float(np.median(distances)),
        "p95_displacement_m": float(np.percentile(distances, 95)),
        "rigid_yaw_deg": math.degrees(math.atan2(rot[1, 0], rot[0, 0])),
        "rigid_translation_m": trans.tolist(),
        "rigid_fit_inliers": int(keep.sum()),
    }


class Check(Node):
    def __init__(self):
        super().__init__("check_imu_map_stability")
        self.phase = "initialization"
        self.bootstrap = ""
        self.status = {}
        self.odometry = deque(maxlen=2000)
        self.raw = {}
        self.pairs = deque(maxlen=2000)
        self.revisions = []
        self.rows = []
        self.tf_rows = []
        self.gt_rows = []
        self.latest_cloud = None
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            String,
            "/localization/status",
            self.on_status,
            qos,
        )
        self.create_subscription(
            String,
            "/simulation/bootstrap_status",
            lambda m: setattr(self, "bootstrap", m.data),
            qos,
        )
        self.create_subscription(Odometry, "/odom", self.odom, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/ground_truth/odom", self.gt, qos_profile_sensor_data)
        self.create_subscription(
            PoseWithCovarianceStamped, "/localization/visual_pose_raw_metric", self.raw_pose, 10
        )
        self.create_subscription(
            PoseWithCovarianceStamped, "/localization/visual_pose_metric", self.fused_pose, 10
        )
        self.create_subscription(PointCloud2, "/localization/landmarks_metric", self.cloud, qos)
        self.create_subscription(TFMessage, "/tf", self.transforms, 100)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)

    def on_status(self, msg):
        self.status = json.loads(msg.data)
        revision = self.status.get("map_revision")
        if not self.revisions or self.revisions[-1][1] != revision:
            self.revisions.append([self.phase, revision, self.status.get("map_stability", {})])

    def odom(self, msg):
        self.odometry.append((stamp(msg), pose_matrix(msg.pose.pose)))

    def gt(self, msg):
        self.gt_rows.append(
            [
                self.phase,
                stamp(msg),
                yaw(pose_matrix(msg.pose.pose)),
                msg.pose.pose.position.x,
                msg.pose.pose.position.y,
            ]
        )

    def raw_pose(self, msg):
        self.raw[round(stamp(msg), 6)] = pose_matrix(msg.pose.pose)
        if len(self.raw) > 3000:
            self.raw.pop(next(iter(self.raw)))

    def fused_pose(self, msg):
        t = stamp(msg)
        raw = self.raw.get(round(t, 6))
        if raw is None or not self.odometry:
            return
        ot, local = min(self.odometry, key=lambda row: abs(row[0] - t))
        if abs(ot - t) > 0.08:
            return
        fused = pose_matrix(msg.pose.pose)
        raw_tf = planar(raw @ np.linalg.inv(local))
        fused_tf = planar(fused @ np.linalg.inv(local))
        self.pairs.append((t, raw_tf, fused_tf))
        self.rows.append(
            [
                self.phase,
                t,
                yaw(local),
                yaw(raw),
                yaw(fused),
                yaw(raw_tf),
                yaw(fused_tf),
                *local[:2, 3],
            ]
        )

    def transforms(self, msg):
        for tf in msg.transforms:
            if tf.header.frame_id == "map" and tf.child_frame_id == "odom":
                q = tf.transform.rotation
                self.tf_rows.append(
                    [
                        self.phase,
                        stamp(tf),
                        math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
                        tf.transform.translation.x,
                        tf.transform.translation.y,
                    ]
                )

    def cloud(self, msg):
        names = {field.name for field in msg.fields}
        if not {"landmark_id", "observations"}.issubset(names):
            return
        points = read_points(msg, skip_nans=False).reshape(-1)
        keep = (points["observations"] >= 5) & np.isfinite(
            np.column_stack([points[n] for n in ("x", "y", "z")])
        ).all(axis=1)
        selected = points[keep]
        xyz = np.column_stack([selected[n] for n in ("x", "y", "z")]).astype(float)
        if not self.pairs:
            return
        t, raw_tf, fused_tf = min(self.pairs, key=lambda row: abs(row[0] - stamp(msg)))
        if abs(t - stamp(msg)) > 0.2:
            return

        def inverse(tf):
            return (xyz - tf[:3, 3]) @ tf[:3, :3]

        self.latest_cloud = {
            "stamp": stamp(msg),
            "ids": selected["landmark_id"].copy(),
            "map": xyz,
            "odom_fused": inverse(fused_tf),
            "odom_raw_shadow": inverse(raw_tf),
        }

    def spin(self):
        rclpy.spin_once(self, timeout_sec=0.05)

    def seconds(self):
        return self.odometry[-1][0]

    def drive(self, phase, vx, vy, wz, duration, output):
        self.phase = phase
        first = self.latest_cloud
        start = self.seconds()
        deadline = time.monotonic() + duration * 20 + 20
        command = Twist()
        command.linear.x = vx
        command.linear.y = vy
        command.angular.z = wz
        while self.seconds() - start < duration:
            self.pub.publish(command)
            self.spin()
            if not self.status.get("usable", False) and self.status.get("stage") != "map_settling":
                self.pub.publish(Twist())
                raise RuntimeError(phase + ": localization unavailable: " + json.dumps(self.status))
            if time.monotonic() > deadline:
                raise RuntimeError(phase + ": movement timeout")
        stop = self.seconds()
        while self.seconds() - stop < 0.8:
            self.pub.publish(Twist())
            self.spin()
            if time.monotonic() > deadline:
                raise RuntimeError(phase + ": settle timeout")
        last = self.latest_cloud
        rows = [r for r in self.rows if r[0] == phase]
        tf = [r for r in self.tf_rows if r[0] == phase]
        gt = [r for r in self.gt_rows if r[0] == phase]
        report = {
            "paired_poses": len(rows),
            "raw_tf_yaw_span_deg": span_deg([r[5] for r in rows]),
            "fused_tf_yaw_span_deg": span_deg([r[6] for r in rows]),
            "actual_tf_yaw_span_deg": span_deg([r[2] for r in tf]),
            "imu_odom_yaw_change_deg": math.degrees(wrap(rows[-1][2] - rows[0][2]))
            if rows
            else None,
            "fused_heading_change_deg": math.degrees(wrap(rows[-1][4] - rows[0][4]))
            if rows
            else None,
            "ground_truth_yaw_change_deg": math.degrees(wrap(gt[-1][2] - gt[0][2])) if gt else None,
        }
        if first is not None and last is not None:
            for key in ("map", "odom_fused", "odom_raw_shadow"):
                report["landmarks_" + key] = cloud_motion(first, last, key)
            for label, cloud in [("start", first), ("end", last)]:
                np.savez(output / (phase + "_" + label + ".npz"), **cloud)
        return report


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "66":
        raise SystemExit("Use isolated ROS_DOMAIN_ID=66")
    root = Path(__file__).resolve().parents[2]
    output = root / "artifacts/check-map-stability"
    output.mkdir(parents=True, exist_ok=True)
    for stale in ("progress.json", "report.json"):
        (output / stale).unlink(missing_ok=True)
    os.environ["GZ_PARTITION"] = "imu_map_" + str(os.getpid())
    rclpy.init()
    node = Check()
    log = (output / "launch.log").open("w")
    process = subprocess.Popen(
        [
            "ros2",
            "launch",
            "robomaster_navigation",
            "demo.launch.py",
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
    report = {
        "passed": False,
        "phases": {},
        "ground_truth": "checker only; not fused into localization",
    }
    start = time.monotonic()
    try:
        while time.monotonic() - start < 500:
            node.spin()
            if process.poll() is not None:
                raise RuntimeError("demo exited")
            if node.bootstrap.startswith("failed"):
                raise RuntimeError(node.bootstrap)
            if (
                node.bootstrap == "done"
                and node.status.get("usable")
                and node.latest_cloud is not None
            ):
                break
        else:
            raise RuntimeError("initialization/landmark ID timeout: " + json.dumps(node.status))
        settle = node.seconds()
        while node.seconds() - settle < 1.0:
            node.pub.publish(Twist())
            node.spin()
        for phase, vx, vy, wz, seconds in [
            ("initial_strafe_left", 0.0, 0.06, 0.0, 5.0),
            ("initial_strafe_right", 0.0, -0.06, 0.0, 5.0),
            ("strafe_left", 0.0, 0.06, 0.0, 5.0),
            ("strafe_right", 0.0, -0.06, 0.0, 5.0),
            ("forward", 0.06, 0.0, 0.0, 3.0),
            ("backward", -0.06, 0.0, 0.0, 3.0),
            ("turn_left", 0.0, 0.0, 0.12, 3.5),
            ("turn_right", 0.0, 0.0, -0.12, 3.5),
        ]:
            result = node.drive(phase, vx, vy, wz, seconds, output)
            report["phases"][phase] = result
            (output / "progress.json").write_text(json.dumps(report, indent=2) + "\n")
            assert result["paired_poses"] >= 8, phase + ": not enough paired poses"
            assert result.get("landmarks_map", {}).get("observable"), (
                phase + ": common landmarks unavailable"
            )
            if "strafe" in phase:
                assert abs(result["ground_truth_yaw_change_deg"]) < 1.0, (
                    phase + ": robot actually rotated"
                )
                assert result["actual_tf_yaw_span_deg"] < 1.5, phase + ": navigation map rotated"
            if phase.startswith("turn"):
                assert abs(result["ground_truth_yaw_change_deg"]) > 15.0, (
                    phase + ": turn not exercised"
                )
                assert (
                    abs(result["fused_heading_change_deg"] - result["ground_truth_yaw_change_deg"])
                    < 3.0
                ), phase + ": real rotation suppressed"
        stable_checks = [
            value["landmarks_map"]["median_displacement_m"] <= 0.05
            and abs(value["landmarks_map"]["rigid_yaw_deg"]) <= 1.0
            for name, value in report["phases"].items()
            if name.startswith("strafe")
        ]
        report["heading_checks_passed"] = True
        report["revisited_map_geometry_passed"] = all(stable_checks)
        assert all(stable_checks), (
            "revisited map geometry still shifts; see matched landmark report"
        )
        report["passed"] = True
    finally:
        if rclpy.ok():
            node.pub.publish(Twist())
        report["wall_s"] = time.monotonic() - start
        report["last_status"] = node.status
        report["map_revisions"] = node.revisions
        try:
            group = Path("/proc/self/cgroup").read_text().strip().split(":")[-1]
            cgroup = Path("/sys/fs/cgroup") / group.lstrip("/")
            report["resources"] = {
                name: (cgroup / name).read_text().strip()
                for name in ("memory.peak", "memory.max", "cpu.max")
            }
        except OSError:
            pass
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (output / "poses.json").write_text(json.dumps(node.rows) + "\n")
        (output / "tf.json").write_text(json.dumps(node.tf_rows) + "\n")
        (output / "ground_truth.json").write_text(json.dumps(node.gt_rows) + "\n")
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

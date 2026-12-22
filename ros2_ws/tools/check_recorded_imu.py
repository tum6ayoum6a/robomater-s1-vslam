#!/usr/bin/env python3
"""Reprocess recorded raw IMU offline; publish nothing and do not run Gazebo."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ros2_ws/src/robomaster_navigation/scripts"))


def main():
    from inertial import Inertial

    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(args.capture / "bag"), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )
    topics = ["/imu/data", "/wheel/odometry", "/localization/imu_input"]
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    types = {
        t.name: get_message(t.type) for t in reader.get_all_topics_and_types() if t.name in topics
    }
    estimator = Inertial()
    wheel_stamp = -float("inf")
    wheel_stopped = False
    raw = []
    fixed = []
    original = []
    while reader.has_next():
        topic, blob, _ = reader.read_next()
        msg = deserialize_message(blob, types[topic])
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if topic == "/wheel/odometry":
            v = msg.twist.twist
            wheel_stamp = t
            wheel_stopped = np.hypot(v.linear.x, v.linear.y) < 0.01 and abs(v.angular.z) < 0.015
        elif topic == "/localization/imu_input":
            original.append([t, msg.angular_velocity.z])
        else:
            a = msg.linear_acceleration
            w = msg.angular_velocity
            estimator.update(
                [a.x, a.y, a.z], [w.x, w.y, w.z], t, abs(t - wheel_stamp) < 0.1 and wheel_stopped
            )
            raw.append([t, w.z])
            fixed.append([t, w.z - estimator.bias[2]])
    truth = np.load(args.capture / "trajectories.npz")["ground_truth_odom"]
    truth_yaw = np.unwrap(Rotation.from_quat(truth[:, 4:8]).as_euler("xyz")[:, 2])
    metrics = {}
    traces = {}
    for key, data in [("raw", raw), ("recorded_processed", original), ("fixed_processed", fixed)]:
        a = np.asarray(data)
        integral = np.r_[0, np.cumsum(np.diff(a[:, 0]) * (a[1:, 1] + a[:-1, 1]) * 0.5)]
        reference = np.interp(a[:, 0], truth[:, 0], truth_yaw)
        error = integral - reference + reference[0]
        metrics[key] = dict(
            samples=len(a),
            final_yaw_error_deg=float(np.degrees(error[-1])),
            p95_yaw_error_deg=float(np.degrees(np.percentile(abs(error), 95))),
        )
        traces[key] = np.column_stack([a[:, 0], np.degrees(error)])
    report = dict(
        metrics=metrics,
        method="integrate body wz against ground-truth yaw; small-tilt planar approximation, not a full EKF replay",
        fixed_bias_rad_s=estimator.bias.tolist(),
    )
    (args.capture / "imu-bias-fix.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(args.capture / "imu-bias-fix.npz", **traces)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read a recorded bag offline; compare poses at sensor timestamps, never replay commands."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import rosbag2_py
from PIL import Image
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation

POSES = [
    "/ground_truth/odom",
    "/odom",
    "/wheel/odometry",
    "/visual_slam/camera_pose",
    "/localization/visual_pose_raw_metric",
]


def open_bag(path, topics):
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    types = {
        t.name: get_message(t.type) for t in reader.get_all_topics_and_types() if t.name in topics
    }
    return reader, types


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    folder = args.capture
    bag = folder / "bag"
    rows = {topic: [] for topic in POSES}
    statuses = []
    gyro = []
    joints = []
    topics = POSES + [
        "/localization/status",
        "/localization/imu_input",
        "/joint_states",
        "/localization/wheel_status",
        "/visual_slam/tracking_status",
    ]
    reader, types = open_bag(bag, topics)
    wheel_events = []
    native_tracking = []
    while reader.has_next():
        topic, data, recorded = reader.read_next()
        msg = deserialize_message(data, types[topic])
        if topic in POSES:
            p = msg.pose.pose
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            rows[topic].append(
                [
                    stamp,
                    p.position.x,
                    p.position.y,
                    p.position.z,
                    p.orientation.x,
                    p.orientation.y,
                    p.orientation.z,
                    p.orientation.w,
                ]
            )
        elif topic == "/localization/status":
            statuses.append([recorded * 1e-9, json.loads(msg.data)])
        elif topic == "/localization/wheel_status":
            d = json.loads(msg.data)
            if d.get("slipping"):
                wheel_events.append(d)
        elif topic == "/visual_slam/tracking_status":
            native_tracking.append([recorded * 1e-9, json.loads(msg.data)])
        elif topic == "/joint_states":
            joints.append(
                [
                    msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                    *[
                        dict(zip(msg.name, msg.position)).get(k, math.nan)
                        for k in ("gimbal_yaw_link_joint", "gimbal_pitch_link_joint")
                    ],
                ]
            )
        else:
            gyro.append(
                [msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, msg.angular_velocity.z]
            )
    arrays = {}
    for topic, data in rows.items():
        a = np.asarray(data, float)
        if not len(a):
            continue
        _, indices = np.unique(a[:, 0], return_index=True)
        arrays[topic] = a[np.sort(indices)]
    truth = arrays["/ground_truth/odom"].copy()
    # Gazebo truth uses world coordinates; wheel/EKF odom starts at the spawn.
    # Remove only the known initial translation, never fit the driven trajectory.
    truth_offset = arrays["/odom"][0, 1:4] - truth[0, 1:4]
    truth[:, 1:4] += truth_offset

    def yaw(a):
        return np.unwrap(Rotation.from_quat(a[:, 4:8]).as_euler("xyz")[:, 2])

    truth_yaw = yaw(truth)
    metrics = {}
    scored = {}
    reference_stamp = next((t for t, d in statuses if d.get("usable")), truth[0, 0])
    for topic, a in arrays.items():
        y = yaw(a)
        ref_y = np.interp(a[:, 0], truth[:, 0], truth_yaw)
        anchor = int(np.argmin(abs(a[:, 0] - reference_stamp)))
        offset = y[anchor] - ref_y[anchor]
        if topic not in ["/visual_slam/camera_pose", "/localization/visual_pose_raw_metric"]:
            offset = y[0] - ref_y[0]
        error = np.arctan2(np.sin(y - ref_y - offset), np.cos(y - ref_y - offset))
        ref = np.column_stack([np.interp(a[:, 0], truth[:, 0], truth[:, i]) for i in (1, 2)])
        pos = np.linalg.norm(a[:, 1:3] - ref, axis=1)
        scored[topic] = np.column_stack([a[:, 0], error, pos, y - offset])
        metrics[topic] = dict(
            samples=len(a),
            yaw_error_p95_deg=float(np.degrees(np.percentile(abs(error), 95))),
            yaw_error_max_deg=float(np.degrees(abs(error).max())),
            last_yaw_error_deg=float(np.degrees(error[-1])),
        )
        if topic in ["/odom", "/wheel/odometry"]:
            metrics[topic].update(
                position_error_p95_m=float(np.percentile(pos, 95)),
                position_error_max_m=float(pos.max()),
            )
    events = []
    previous = None
    faults = {}
    for t, d in statuses:
        key = (
            d.get("stella", {}).get("state"),
            d.get("usable"),
            d.get("reason"),
            d.get("map_revision"),
        )
        if key != previous:
            events.append(
                dict(
                    recorded_ros_s=t,
                    state=key[0],
                    usable=key[1],
                    reason=key[2],
                    map_revision=key[3],
                    innovation=d.get("pose_innovation"),
                )
            )
            previous = key
        f = d.get("first_fault")
        if f:
            faults[str(f["stamp_ros_s"])] = f
    fault_comparisons = []
    for f in faults.values():
        t = f["stamp_ros_s"]
        comparison = dict(fault=f, poses={})
        for topic, a in scored.items():
            i = int(np.argmin(abs(a[:, 0] - t)))
            comparison["poses"][topic] = dict(
                stamp_delta_s=float(a[i, 0] - t),
                yaw_error_deg=float(np.degrees(a[i, 1])),
                position_error_m=float(a[i, 2]) if topic in ["/odom", "/wheel/odometry"] else None,
            )
        fault_comparisons.append(comparison)
    gyro = np.asarray(gyro)
    gyro_stats = {}
    if len(gyro) > 1:
        integrated = np.r_[0, np.cumsum(np.diff(gyro[:, 0]) * (gyro[1:, 1] + gyro[:-1, 1]) * 0.5)]
        ref = np.interp(gyro[:, 0], truth[:, 0], truth_yaw)
        err = integrated - ref + ref[0]
        gyro_stats = dict(
            last_error_deg=float(np.degrees(err[-1])),
            p95_error_deg=float(np.degrees(np.percentile(abs(err), 95))),
        )
    native_states = {}
    native_changes = []
    previous_native = None
    for t, status in native_tracking:
        state = status.get("state")
        native_states[state] = native_states.get(state, 0) + 1
        if state != previous_native:
            native_changes.append(dict(recorded_ros_s=t, state=state))
            previous_native = state
    ages = [d["input_age_ros_s"] for _, d in native_tracking if "input_age_ros_s" in d]
    summary = dict(
        native_tracking=dict(
            states=native_states,
            transitions=native_changes,
            input_age_p95_s=float(np.percentile(ages, 95)) if ages else None,
            input_age_max_s=max(ages) if ages else None,
        ),
        ground_truth_translation_to_odom_m=truth_offset.tolist(),
        metrics=metrics,
        gyro_integral=gyro_stats,
        first_usable_ros_s=reference_stamp,
        events=events,
        faults=fault_comparisons,
        wheel_slip_status_samples=len(wheel_events),
        gimbal_max_abs_rad=None
        if not joints
        else np.nanmax(abs(np.asarray(joints)[:, 1:]), axis=0).tolist(),
    )
    (folder / "analysis.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(
        folder / "trajectories.npz",
        **{k.strip("/").replace("/", "_"): v for k, v in arrays.items()},
    )
    # Save a few actual camera frames around each fault, or representative views if no fault.
    targets = []
    for f in faults.values():
        targets.extend([f["stamp_ros_s"] + delta for delta in (-2, -1, 0, 1, 2)])
    if not targets:
        targets = np.linspace(truth[0, 0], truth[-1, 0], 6).tolist()
    reader, types = open_bag(bag, ["/camera/image_raw"])
    best = {}
    image_stamps = []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        msg = deserialize_message(data, types[topic])
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        image_stamps.append(t)
        for target in targets:
            delta = abs(t - target)
            if target not in best or delta < best[target][0]:
                best[target] = (delta, msg)
    if len(image_stamps) > 1:
        summary["recorded_camera"] = dict(
            frames=len(image_stamps),
            mean_hz=(len(image_stamps) - 1) / (image_stamps[-1] - image_stamps[0]),
            max_gap_s=float(np.max(np.diff(image_stamps))),
        )
    (folder / "analysis.json").write_text(json.dumps(summary, indent=2))
    images = folder / "frames"
    images.mkdir(exist_ok=True)
    for target, (delta, msg) in best.items():
        mode = "RGB" if msg.encoding == "rgb8" else "BGR"
        image = Image.frombytes(
            "RGB", (msg.width, msg.height), bytes(msg.data), "raw", mode, msg.step
        )
        image.save(images / f"camera-{target:.3f}.jpg", quality=90)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/robomaster-tracking-mpl")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for topic in [
        "/odom",
        "/wheel/odometry",
        "/visual_slam/camera_pose",
        "/localization/visual_pose_raw_metric",
    ]:
        if topic not in scored:
            continue
        a = scored[topic]
        axes[0].plot(a[:, 0] - truth[0, 0], np.degrees(a[:, 1]), label=topic)
        if topic in ["/odom", "/wheel/odometry"]:
            axes[1].plot(a[:, 0] - truth[0, 0], a[:, 2], label=topic)
    axes[0].set(
        xlabel="Simulation time (s)",
        ylabel="Heading error (degrees)",
        title="Heading vs withheld ground truth",
    )
    axes[1].set(
        xlabel="Simulation time (s)",
        ylabel="Position error (m)",
        title="Local odometry vs ground truth",
    )
    for ax in axes:
        ax.grid()
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "tracking-errors.png", dpi=150)
    plt.close(fig)
    print(
        json.dumps(
            dict(metrics=metrics, gyro_integral=gyro_stats, faults=fault_comparisons), indent=2
        )
    )


if __name__ == "__main__":
    main()

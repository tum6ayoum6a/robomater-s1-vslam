#!/usr/bin/env python3
"""Replay only recorded camera/clock into isolated stella, without Gazebo or commands."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[2]


def stop(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def score_replay(capture, output):
    from scipy.spatial.transform import Rotation

    a = np.load(output / "camera_poses.npz")["poses"]
    original = np.load(capture / "trajectories.npz")
    truth = original["ground_truth_odom"]
    ty = np.unwrap(Rotation.from_quat(truth[:, 4:8]).as_euler("xyz")[:, 2])
    y = np.unwrap(Rotation.from_quat(a[:, 4:8]).as_euler("xyz")[:, 2])
    reference = np.interp(a[:, 0], truth[:, 0], ty)
    offset = y[0] - reference[0]
    error = np.degrees(np.arctan2(np.sin(y - reference - offset), np.cos(y - reference - offset)))
    statuses = json.loads((output / "tracking.json").read_text())
    states, changes = {}, []
    previous = None
    for stamp, status in statuses:
        state = status["state"]
        states[state] = states.get(state, 0) + 1
        if state != previous:
            changes.append(dict(t=stamp, state=state))
            previous = state
    live = original["visual_slam_camera_pose"]
    report = dict(
        poses=len(a),
        max_yaw_error_deg=float(abs(error).max()),
        p95_yaw_error_deg=float(np.percentile(abs(error), 95)),
        states=states,
        transitions=changes,
        at_faults=[],
        live_pose_samples_in_window=int(((live[:, 0] >= a[0, 0]) & (live[:, 0] <= a[-1, 0])).sum()),
        same_processed_frame_sequence_verified=False,
    )
    baseline = json.loads((capture / "analysis.json").read_text())
    for fault in baseline["faults"]:
        stamp = fault["fault"]["stamp_ros_s"]
        if stamp > a[-1, 0]:
            continue
        index = int(np.argmin(abs(a[:, 0] - stamp)))
        report["at_faults"].append(
            dict(t=stamp, dt=float(a[index, 0] - stamp), yaw_error_deg=float(error[index]))
        )
    (output / "comparison.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("--seconds", type=float, default=200)
    parser.add_argument("--rate", type=float, default=1.0)
    args = parser.parse_args()
    if os.environ.get("ROS_DOMAIN_ID") != "70":
        raise SystemExit("Requires isolated ROS_DOMAIN_ID=70")
    if not 0 < args.seconds <= 600 or not 0 < args.rate <= 2:
        raise ValueError("Invalid bounded playback settings")
    out = args.capture / "replay-camera"
    out.mkdir(exist_ok=False)
    rclpy.init()
    node = Node(
        "recorded_camera_check", parameter_overrides=[Parameter("use_sim_time", value=True)]
    )
    poses = []
    statuses = []

    def pose(msg):
        p = msg.pose.pose
        poses.append(
            [
                msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                p.position.x,
                p.position.y,
                p.position.z,
                p.orientation.x,
                p.orientation.y,
                p.orientation.z,
                p.orientation.w,
            ]
        )

    def status(msg):
        statuses.append([node.get_clock().now().nanoseconds * 1e-9, json.loads(msg.data)])

    node.create_subscription(Odometry, "/visual_slam/camera_pose", pose, qos_profile_sensor_data)
    node.create_subscription(String, "/visual_slam/tracking_status", status, 10)
    log = (out / "launch.log").open("w")
    play_log = (out / "play.log").open("w")
    launch = play = None
    started = time.monotonic()
    try:
        launch = subprocess.Popen(
            [
                "ros2",
                "launch",
                "robomaster_navigation",
                "stella.launch.py",
                "vocab:=" + str(ROOT / "ros2_ws/assets/orb_vocab.fbow"),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + 30
        while node.count_subscribers("/camera/image_raw") == 0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if time.monotonic() > deadline:
                raise RuntimeError("stella camera subscriber not ready")
        # Strict allowlist: never replay recorded cmd_vel or robot actuator topics.
        play = subprocess.Popen(
            [
                "ros2",
                "bag",
                "play",
                str(args.capture / "bag"),
                "--topics",
                "/clock",
                "/camera/image_raw",
                "--rate",
                str(args.rate),
                "--playback-duration",
                str(args.seconds),
                "--disable-keyboard-controls",
                "--read-ahead-queue-size",
                "50",
            ],
            stdout=play_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + args.seconds / args.rate + 40
        while play.poll() is None:
            rclpy.spin_once(node, timeout_sec=0.01)
            if time.monotonic() > deadline:
                raise RuntimeError("Playback time budget exceeded")
        if play.returncode:
            raise RuntimeError("rosbag playback failed")
        until = time.monotonic() + 2
        while time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=0.01)
    finally:
        stop(play)
        stop(launch)
        np.savez_compressed(out / "camera_poses.npz", poses=np.asarray(poses))
        (out / "tracking.json").write_text(json.dumps(statuses))
        (out / "run.json").write_text(
            json.dumps(
                dict(
                    wall_s=time.monotonic() - started,
                    seconds=args.seconds,
                    rate=args.rate,
                    poses=len(poses),
                    statuses=len(statuses),
                    gazebo=False,
                    replayed_topics=["/clock", "/camera/image_raw"],
                ),
                indent=2,
            )
        )
        log.close()
        play_log.close()
        node.destroy_node()
        rclpy.shutdown()
    print(json.dumps(score_replay(args.capture, out), indent=2))


if __name__ == "__main__":
    main()

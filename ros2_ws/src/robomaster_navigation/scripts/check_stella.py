#!/usr/bin/env python3
"""Check monocular tracking on moving simulated RGB; no ground truth input to SLAM."""

import json
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseArray, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from std_srvs.srv import Trigger


def main():
    rclpy.init()
    node = Node("check_stella")
    state = {"frames": 0}
    poses = []
    state["landmarks"] = 0
    state["filtered"] = 0
    raw_snapshots = {}
    filtered_snapshots = {}

    def cloud(message):
        assert message.header.frame_id == "visual_map"
        count = sum(
            1
            for p in read_points(message, field_names=("x", "y", "z"), skip_nans=True)
            if all(math.isfinite(float(v)) for v in p)
        )
        state["landmarks"] = max(state["landmarks"], count)
        assert "observations" in {f.name for f in message.fields}
        raw_snapshots[(message.header.stamp.sec, message.header.stamp.nanosec)] = list(
            read_points(message, field_names=("x", "y", "z", "observations"), skip_nans=False)
        )

    node.create_subscription(
        PointCloud2,
        "/visual_slam/landmarks",
        cloud,
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )

    def filtered(message):
        assert message.header.frame_id == "visual_map"
        points = list(
            read_points(message, field_names=("x", "y", "z", "observations"), skip_nans=False)
        )
        for point in points:
            assert all(math.isfinite(float(point[name])) for name in ("x", "y", "z"))
            assert int(point["observations"]) >= 3, "Unreliable point passed filter"
        state["filtered"] = max(state["filtered"], len(points))
        filtered_snapshots[(message.header.stamp.sec, message.header.stamp.nanosec)] = points

    node.create_subscription(
        PointCloud2,
        "/visual_slam/landmarks_filtered",
        filtered,
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    node.create_subscription(
        Odometry, "/odom", lambda m: state.update(odom=m), qos_profile_sensor_data
    )

    def pose(message):
        p = message.pose.pose.position
        if all(math.isfinite(v) for v in (p.x, p.y, p.z)):
            poses.append([p.x, p.y, p.z])

    node.create_subscription(Odometry, "/visual_slam/camera_pose", pose, 10)
    node.create_subscription(
        PoseArray, "/visual_slam/keyframes", lambda m: state.update(frames=state["frames"] + 1), 10
    )
    pub = node.create_publisher(Twist, "/cmd_vel", 10)

    def spin_until(condition, timeout):
        end = time.monotonic() + timeout
        while not condition():
            rclpy.spin_once(node, timeout_sec=0.05)
            if time.monotonic() > end:
                raise RuntimeError(
                    f"stella check timed out; processed image callbacks={state['frames']}, poses={len(poses)}"
                )

    def sim_time():
        s = state["odom"].header.stamp
        return s.sec + s.nanosec * 1e-9

    try:
        spin_until(lambda: "odom" in state, 90)
        for x, y, seconds in [(-0.12, 0.0, 7), (0.0, 0.12, 5), (0.12, 0.0, 5)]:
            command = Twist()
            command.linear.x = x
            command.linear.y = y
            start = sim_time()
            deadline = time.monotonic() + seconds * 40 + 30
            while sim_time() - start < seconds:
                pub.publish(command)
                rclpy.spin_once(node, timeout_sec=0.05)
                if time.monotonic() > deadline:
                    raise RuntimeError("Physics too slow for SLAM test")
        print(f"Processed image callbacks: {state['frames']}; poses: {len(poses)}", flush=True)
        pub.publish(Twist())
        spin_until(
            lambda: len(poses) > 10 and state["landmarks"] > 10 and state["filtered"] > 10, 30
        )
        paired = sorted(set(raw_snapshots) & set(filtered_snapshots))
        assert paired, "No matching raw/filtered snapshot timestamps"
        removed = 0
        for stamp in paired:
            raw = raw_snapshots[stamp]
            expected = [
                tuple(p)
                for p in raw
                if int(p["observations"]) >= 3
                and all(math.isfinite(float(p[name])) for name in ("x", "y", "z"))
            ]
            actual = [tuple(p) for p in filtered_snapshots[stamp]]
            assert actual == expected, "Filtered cloud changed coordinates or subset"
            removed = max(removed, len(raw) - len(actual))
        save = node.create_client(Trigger, "/visual_slam/save_filtered_map")
        assert save.wait_for_service(timeout_sec=10)
        future = save.call_async(Trigger.Request())
        spin_until(future.done, 15)
        result = future.result()
        assert result.success, result.message
        saved = Path(result.message)
        assert saved.is_file() and saved.read_text().startswith("ply\nformat ascii 1.0")
        extent = max(math.dist(p, poses[0]) for p in poses)
        assert extent > 0.01, "SLAM pose did not change"
        report = {
            "passed": True,
            "finite_landmarks": state["landmarks"],
            "filtered_landmarks": state["filtered"],
            "paired_snapshots_checked": len(paired),
            "max_points_removed": removed,
            "saved_map": str(saved),
            "pose_samples": len(poses),
            "trajectory_extent_scale_free": extent,
            "poses": poses,
            "metric_alignment": False,
        }
        output = Path("artifacts/stella")
        output.mkdir(parents=True, exist_ok=True)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "poses"}, indent=2))
    finally:
        pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

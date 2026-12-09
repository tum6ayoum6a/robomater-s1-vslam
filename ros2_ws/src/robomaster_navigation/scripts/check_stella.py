#!/usr/bin/env python3
"""Check monocular tracking on moving simulated RGB; no ground truth input to SLAM."""

import argparse
import json
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from std_msgs.msg import String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metric", action="store_true")
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    if args.bootstrap and not args.metric:
        parser.error("--bootstrap requires --metric")
    rclpy.init()
    node = Node("check_stella")
    state = {"frames": 0}
    poses = []
    ground_truth = []
    local_poses = []
    metric_poses = []
    state["metric_points"] = 0
    state["debug_frames"] = 0
    state["status_marker"] = False
    status_stages = set()
    prealignment_points = []

    def timed_pose(msg, pose):
        return (
            msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            pose.position.x,
            pose.position.y,
            math.atan2(
                2
                * (
                    pose.orientation.w * pose.orientation.z
                    + pose.orientation.x * pose.orientation.y
                ),
                1 - 2 * (pose.orientation.y**2 + pose.orientation.z**2),
            ),
        )

    if args.metric:

        def debug_frame(_msg):
            state["debug_frames"] += 1

        node.create_subscription(
            Image, "/visual_slam/debug_image", debug_frame, qos_profile_sensor_data
        )
        node.create_subscription(
            String,
            "/simulation/bootstrap_status",
            lambda m: state.update(bootstrap=m.data),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

        def alignment_status(msg):
            status = json.loads(msg.data)
            state["alignment"] = status
            status_stages.add(status.get("stage"))
            if not status["aligned"]:
                prealignment_points.append(status.get("filtered_points", 0))

        def marker(msg):
            assert msg.header.frame_id == "odom"
            assert msg.type == Marker.TEXT_VIEW_FACING and "RGB" in msg.text
            state["status_marker"] = True

        node.create_subscription(
            Marker,
            "/localization/status_marker",
            marker,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        node.create_subscription(
            Odometry,
            "/ground_truth/odom",
            lambda m: ground_truth.append(timed_pose(m, m.pose.pose)),
            qos_profile_sensor_data,
        )
        node.create_subscription(
            Odometry, "/odom", lambda m: local_poses.append(timed_pose(m, m.pose.pose)), 10
        )
        node.create_subscription(
            PoseWithCovarianceStamped,
            "/localization/visual_pose_metric",
            lambda m: metric_poses.append(timed_pose(m, m.pose.pose)),
            10,
        )
        node.create_subscription(
            String,
            "/localization/status",
            alignment_status,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

        def metric_cloud(msg):
            assert msg.header.frame_id == "map"
            state["metric_points"] = max(state["metric_points"], msg.width * msg.height)

        node.create_subscription(
            PointCloud2,
            "/localization/landmarks_metric",
            metric_cloud,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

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

    def drive(x, y, yaw, seconds):
        command = Twist()
        command.linear.x = x
        command.linear.y = y
        command.angular.z = yaw
        start = sim_time()
        deadline = time.monotonic() + seconds * 40 + 30
        while sim_time() - start < seconds:
            pub.publish(command)
            rclpy.spin_once(node, timeout_sec=0.05)
            if time.monotonic() > deadline:
                raise RuntimeError("Physics too slow for SLAM test")

    try:
        spin_until(lambda: "odom" in state, 90)
        if args.bootstrap:
            spin_until(lambda: state.get("bootstrap", "").startswith(("done", "failed")), 360)
            assert state["bootstrap"] == "done", state["bootstrap"]
        else:
            for segment in [(-0.12, 0.0, 0.0, 7), (0.0, 0.12, 0.0, 5), (0.12, 0.0, 0.0, 5)]:
                drive(*segment)
            if args.metric:
                # Initialization can consume part of the first leg. Obtain more data
                # instead of accepting an underconstrained metric fit.
                for _ in range(2):
                    if state.get("alignment", {}).get("aligned"):
                        break
                    drive(-0.12, 0.0, 0.0, 4)
                    drive(0.0, -0.12, 0.0, 4)
                drive(0.0, 0.0, 0.2, 3)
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
        if args.metric:
            spin_until(lambda: len(metric_poses) > 5 and state["metric_points"] > 10, 30)

            def errors(samples):
                distances = []
                for sample in samples:
                    gt = min(ground_truth, key=lambda p: abs(p[0] - sample[0]))
                    if abs(gt[0] - sample[0]) < 0.08:
                        distances.append(math.hypot(sample[1] - gt[1], sample[2] - gt[2]))
                assert len(distances) > 5
                return sorted(distances)

            local_errors, metric_errors = errors(local_poses), errors(metric_poses)
            report["metric"] = {
                "alignment": state.get("alignment"),
                "pose_samples": len(metric_poses),
                "metric_landmarks": state["metric_points"],
                "local_xy_max_error_m": max(local_errors),
                "visual_xy_median_error_m": metric_errors[len(metric_errors) // 2],
                "visual_xy_max_error_m": max(metric_errors),
            }
            print("METRIC_DIAGNOSTICS: " + json.dumps(report["metric"]), flush=True)
            assert report["metric"]["alignment"]["aligned"]
            assert state["status_marker"], "No localization status marker"
            assert state["debug_frames"] > 0, "No ORB debug images"
            assert state["alignment"].get("stella", {}).get("processed_frames", 0) > 0
            report["metric"]["bootstrap"] = state.get("bootstrap")
            report["metric"]["debug_images"] = state["debug_frames"]
            report["metric"]["status_stages_seen"] = sorted(s for s in status_stages if s)
            report["metric"]["filtered_points_before_alignment"] = max(
                prealignment_points, default=0
            )
            save_metric = node.create_client(Trigger, "/localization/save_metric_map")
            assert save_metric.wait_for_service(timeout_sec=10)
            metric_future = save_metric.call_async(Trigger.Request())
            spin_until(metric_future.done, 15)
            metric_result = metric_future.result()
            assert metric_result.success, metric_result.message
            assert Path(metric_result.message).read_text().startswith("ply\nformat ascii 1.0")
            report["metric"]["saved_metric_map"] = metric_result.message
            assert max(local_errors) < 0.15, "Local EKF does not track physical motion"
            assert report["metric"]["visual_xy_median_error_m"] < 0.25
            assert report["metric"]["visual_xy_max_error_m"] < 0.5
            if not args.bootstrap:
                assert abs(local_poses[-1][3] - ground_truth[-1][3]) < 0.1, "Gyro yaw mismatch"
                assert abs(ground_truth[-1][3]) > 0.4, "Rotation not exercised"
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

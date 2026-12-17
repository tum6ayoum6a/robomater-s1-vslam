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
    switch_check = os.environ.get("ROBOMASTER_TEST_TOF_SWITCH") == "true"
    stress = os.environ.get("ROBOMASTER_MAP_STRESS") == "true"
    front_only = stress or switch_check or os.environ.get("ROBOMASTER_FLOOR_FRONT_ONLY") == "true"
    output = root / (
        "artifacts/check-map-stress"
        if stress
        else "artifacts/check-tof-switch"
        if switch_check
        else "artifacts/check-floor-front"
        if front_only
        else "artifacts/check-floor-turns"
    )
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
    from nav_msgs.msg import OccupancyGrid
    from rclpy.parameter import Parameter
    from rclpy.parameter_client import AsyncParameterClient

    source_maps = {}

    def receive_map(msg, key):
        source_maps[key] = msg

    for key, topic in [("tof", "/obstacles/tof_map"), ("visual", "/obstacles/visual_map")]:
        node.create_subscription(
            OccupancyGrid,
            topic,
            lambda m, k=key: receive_map(m, k),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
    node.create_subscription(
        String,
        "/obstacles/source_status",
        lambda m: node.state.update(obstacle_sources=json.loads(m.data)),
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
            *(["tof_mapping:=true"] if switch_check else []),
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
        if stress:
            from scipy.ndimage import label

            samples = []
            seen_stamp = None
            start_wall = time.monotonic()
            start_sim = node.odom.header.stamp.sec + node.odom.header.stamp.nanosec * 1e-9
            # Closed, low-speed local excursions; alternating turns and strafing.
            # 12 segments x 15 simulated seconds = three minutes after warm-up.
            for segment in range(12):
                segment_start = node.odom.header.stamp.sec + node.odom.header.stamp.nanosec * 1e-9
                deadline = time.monotonic() + 100
                while (
                    node.odom.header.stamp.sec
                    + node.odom.header.stamp.nanosec * 1e-9
                    - segment_start
                    < 15
                ):
                    cmd = Twist()
                    phase = segment % 4
                    if phase == 0:
                        cmd.linear.y = 0.025
                    elif phase == 1:
                        cmd.angular.z = 0.12
                    elif phase == 2:
                        cmd.linear.y = -0.025
                    else:
                        cmd.angular.z = -0.12
                    node.pub.publish(cmd)
                    node.spin()
                    if time.monotonic() > deadline:
                        raise RuntimeError("stress segment timeout")
                    if node.map is not None:
                        stamp = (node.map.header.stamp.sec, node.map.header.stamp.nanosec)
                        if stamp != seen_stamp:
                            seen_stamp = stamp
                            grid = np.array(node.map.data, np.int8).reshape(
                                node.map.info.height, node.map.info.width
                            )
                            components, count = label(grid == 100)
                            largest = int(np.bincount(components.ravel())[1:].max()) if count else 0
                            samples.append(
                                dict(
                                    sim_s=node.odom.header.stamp.sec
                                    + node.odom.header.stamp.nanosec * 1e-9,
                                    occupied=int((grid == 100).sum()),
                                    largest_component_cells=largest,
                                    sources=node.state.get("obstacle_sources", {}).copy(),
                                    usable=node.state.get("localization", {}).get("usable", False),
                                )
                            )
                snapshot("stress-" + str(segment + 1))
            report["stress"] = dict(
                wall_s=time.monotonic() - start_wall,
                simulated_s=node.odom.header.stamp.sec
                + node.odom.header.stamp.nanosec * 1e-9
                - start_sim,
                samples=samples,
                max_occupied=max(s["occupied"] for s in samples),
                max_component_cells=max(s["largest_component_cells"] for s in samples),
                tof_always_excluded=all(
                    s["sources"].get("occupied_tof") == 0
                    and not s["sources"].get("tof_mapping_enabled", True)
                    for s in samples
                ),
            )
            assert report["stress"]["tof_always_excluded"]

        if switch_check:
            coast(3)
            report["sources_before"] = node.state["obstacle_sources"].copy()
            before = np.array(node.map.data, np.int8).reshape(
                node.map.info.height, node.map.info.width
            )
            before_tof = np.array(source_maps["tof"].data, np.int8).reshape(before.shape)
            before_visual = np.array(source_maps["visual"].data, np.int8).reshape(before.shape)
            assert report["sources_before"]["occupied_tof_only"] > 0, "No ToF-only cells to test"
            client = AsyncParameterClient(node, "/obstacle_mapping")
            assert client.wait_for_services(timeout_sec=5)
            future = client.set_parameters([Parameter("tof_mapping_enabled", value=False)])
            node.wait(future.done, 5)
            assert future.result().results[0].successful
            node.wait(
                lambda: (
                    not node.state.get("obstacle_sources", {}).get("tof_mapping_enabled", True)
                    and node.state["obstacle_sources"]["occupied_tof"] == 0
                ),
                5,
            )
            coast(3)
            snapshot("tof-excluded")
            report["sources_after"] = node.state["obstacle_sources"].copy()
            after = np.array(node.map.data, np.int8).reshape(before.shape)
            report["occupied_cells_removed"] = int(((before == 100) & (after != 100)).sum())
            assert report["occupied_cells_removed"] > 0
            assert report["sources_after"]["occupied_tof"] == 0
            np.savez_compressed(
                output / "source-comparison.npz",
                before=before,
                before_tof=before_tof,
                before_visual=before_visual,
                after=after,
                resolution=node.map.info.resolution,
            )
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

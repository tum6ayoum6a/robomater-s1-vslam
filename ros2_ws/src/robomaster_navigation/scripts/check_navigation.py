#!/usr/bin/env python3
"""Send a goal past the central obstacle and check action success and physical clearance."""

import json
import math
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data


def main():
    rclpy.init()
    node = Node("check_navigation", parameter_overrides=[Parameter("use_sim_time", value=True)])
    latest = {}
    track = []

    def gt(message):
        p = message.pose.pose.position
        latest["gt"] = (p.x, p.y)
        track.append((p.x, p.y))

    node.create_subscription(Odometry, "/ground_truth/odom", gt, qos_profile_sensor_data)
    node.create_subscription(OccupancyGrid, "/map", lambda m: latest.update(map=m), 10)
    client = ActionClient(node, NavigateToPose, "/navigate_to_pose")
    deadline = time.monotonic() + 180
    while "map" not in latest or not client.server_is_ready():
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.monotonic() > deadline:
            raise RuntimeError("Map or Nav2 action server not ready")
    target = PoseStamped()
    target.header.frame_id = "map"
    target.header.stamp = node.get_clock().now().to_msg()
    target.pose.position.x = 2.5
    target.pose.position.y = 0.0
    target.pose.orientation.w = 1.0
    future = client.send_goal_async(NavigateToPose.Goal(pose=target))
    rclpy.spin_until_future_complete(node, future, timeout_sec=20)
    handle = future.result()
    if handle is None or not handle.accepted:
        raise RuntimeError("Goal rejected")
    result = handle.get_result_async()
    deadline = time.monotonic() + 300
    while not result.done():
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.monotonic() > deadline:
            handle.cancel_goal_async()
            raise RuntimeError("Navigation wall-clock timeout")
    # Central box spans x=[1.0,1.6], y=[-.45,.45]. Footprint must remain outside.
    assert result.result().status == GoalStatus.STATUS_SUCCEEDED, str(result.result())
    assert track and math.hypot(track[-1][0] - 2.5, track[-1][1]) < 0.35
    assert all(not (0.82 < x < 1.78 and -0.60 < y < 0.60) for x, y in track), (
        "Robot entered obstacle clearance envelope"
    )
    output = Path("artifacts/navigation")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": True,
        "final_gt": track[-1],
        "samples": len(track),
        "max_lateral_detour_m": max(abs(y) for _, y in track),
        "localization": "diagnostic simulated lidar + slam_toolbox; not monocular",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

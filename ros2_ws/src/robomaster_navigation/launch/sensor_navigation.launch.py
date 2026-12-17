"""Sensor-only mapping and minimal Nav2 stack; no map server, AMCL or scan."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    share = get_package_share_directory("robomaster_navigation")
    configured_params = RewrittenYaml(
        source_file=share + "/config/sensor_nav2.yaml",
        param_rewrites={"use_sim_time": LaunchConfiguration("use_sim_time")},
        convert_types=True,
    )
    servers = [
        ("nav2_controller", "controller_server"),
        ("nav2_planner", "planner_server"),
        ("nav2_behaviors", "behavior_server"),
        ("nav2_bt_navigator", "bt_navigator"),
    ]
    nodes = [
        Node(
            package=package,
            executable=name,
            name=name,
            parameters=[
                configured_params,
                {
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                    "default_nav_to_pose_bt_xml": share + "/config/known_space.xml",
                    "default_nav_through_poses_bt_xml": share + "/config/known_space.xml",
                },
            ],
            remappings=[("cmd_vel", "/navigation/cmd_vel")]
            + (
                [
                    ("navigate_to_pose", "/navigation/navigate_to_pose"),
                    ("goal_pose", "/navigation/native_goal_pose_unused"),
                ]
                if name == "bt_navigator"
                else []
            ),
            output="screen",
        )
        for package, name in servers
    ]
    nodes += [
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_sensor_navigation",
            parameters=[
                {
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                    "autostart": False,
                    "node_names": [name for _, name in servers],
                }
            ],
            output="screen",
        )
    ]
    for name in (
        "obstacle_mapping.py",
        "navigation_guard.py",
        "navigation_gateway.py",
        "navigation_startup.py",
    ):
        node = Node(
            package="robomaster_navigation",
            executable=name,
            parameters=[{"use_sim_time": LaunchConfiguration("use_sim_time")}]
            + (
                [
                    {
                        "camera_map_enabled": LaunchConfiguration("camera_map"),
                        "tof_mapping_enabled": LaunchConfiguration("tof_mapping"),
                        "camera_mask": share + "/config/camera_mask.png",
                    }
                ]
                if name == "obstacle_mapping.py"
                else []
            ),
            output="screen",
        )
        nodes.extend(
            [
                node,
                RegisterEventHandler(
                    OnProcessExit(
                        target_action=node,
                        on_exit=[
                            EmitEvent(
                                event=Shutdown(reason="Required navigation gate or mapper exited")
                            )
                        ],
                    )
                ),
            ]
        )
    nodes.append(
        Node(
            package="robomaster_navigation",
            executable="relative_depth.py",
            prefix=LaunchConfiguration("perception_python"),
            parameters=[
                {
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                    "model_path": LaunchConfiguration("floor_model"),
                    "device": LaunchConfiguration("perception_device"),
                }
            ],
            condition=IfCondition(LaunchConfiguration("camera_map")),
            output="screen",
        )
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("camera_map", default_value="false"),
            DeclareLaunchArgument("tof_mapping", default_value="false"),
            DeclareLaunchArgument(
                "floor_model",
                default_value=os.environ.get(
                    "ROBOMASTER_FLOOR_MODEL",
                    str(Path.cwd() / "ros2_ws/assets/depth-anything-small"),
                ),
            ),
            DeclareLaunchArgument("perception_device", default_value="auto"),
            DeclareLaunchArgument(
                "perception_python",
                default_value=os.environ.get("ROBOMASTER_PERCEPTION_PYTHON", "/usr/bin/python3"),
            ),
        ]
        + nodes
    )

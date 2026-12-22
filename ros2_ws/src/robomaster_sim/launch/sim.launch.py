"""Gazebo + ROS topics. No localization, map or ground-truth substitution is enabled."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    sim = get_package_share_directory("robomaster_sim")
    description = get_package_share_directory("robomaster_description")
    gui = LaunchConfiguration("gui")
    server = ExecuteProcess(
        cmd=["gz", "sim", "-r", "-s", "--render-engine", "ogre", LaunchConfiguration("world")],
        output="screen",
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("gui", default_value="false"),
            DeclareLaunchArgument("world", default_value=sim + "/worlds/room.sdf"),
            DeclareLaunchArgument("metric", default_value="false"),
            DeclareLaunchArgument("software_rendering", default_value="false"),
            SetEnvironmentVariable(
                "GZ_SIM_RESOURCE_PATH",
                description + "/models:" + os.environ.get("GZ_SIM_RESOURCE_PATH", ""),
            ),
            SetEnvironmentVariable(
                "LIBGL_ALWAYS_SOFTWARE",
                "1",
                condition=IfCondition(LaunchConfiguration("software_rendering")),
            ),
            server,
            RegisterEventHandler(
                OnProcessExit(
                    target_action=server,
                    on_exit=[EmitEvent(event=Shutdown(reason="Gazebo server exited"))],
                )
            ),
            ExecuteProcess(
                cmd=[
                    "gz",
                    "sim",
                    "-g",
                    "--gui-config",
                    sim + "/config/gazebo_gui.config",
                    "--render-engine",
                    "ogre",
                ],
                condition=IfCondition(gui),
                output="screen",
            ),
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                parameters=[
                    {
                        "config_file": PythonExpression(
                            [
                                "'" + sim + "/config/bridge_localization.yaml' if '",
                                LaunchConfiguration("metric"),
                                "' == 'true' else '" + sim + "/config/bridge.yaml'",
                            ]
                        ),
                        "use_sim_time": True,
                    }
                ],
                output="screen",
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[
                    {
                        "robot_description": open(description + "/urdf/robomaster.urdf").read(),
                        "use_sim_time": True,
                    }
                ],
                output="screen",
            ),
            Node(
                package="robomaster_sim",
                executable="tof_range.py",
                parameters=[{"use_sim_time": True}],
                output="screen",
            ),
            Node(
                package="robomaster_sim",
                executable="sim_control.py",
                parameters=[{"use_sim_time": True}],
                output="screen",
            ),
        ]
    )

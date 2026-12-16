"""Wheel/gyro/accelerometer local EKF plus experimental monocular Sim(3) alignment."""

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("robomaster_navigation")
    nodes = [
        Node(
            package="robomaster_navigation",
            executable="localization_inputs.py",
            parameters=[{"use_sim_time": True}],
            output="screen",
        ),
        Node(
            package="robot_localization",
            executable="ekf_node",
            name="ekf_local",
            parameters=[share + "/config/local_ekf.yaml"],
            remappings=[("odometry/filtered", "/odom")],
            output="screen",
        ),
        Node(
            package="robomaster_navigation",
            executable="metric_alignment.py",
            parameters=[share + "/config/heading_fusion.yaml"],
            output="screen",
        ),
    ]
    handlers = [
        RegisterEventHandler(
            OnProcessExit(
                target_action=node,
                on_exit=[EmitEvent(event=Shutdown(reason="Required localization node exited"))],
            )
        )
        for node in nodes
    ]
    return LaunchDescription(nodes + handlers)

"""Monocular RGB SLAM; scale-free pose stays separate from metric Nav2 localization."""

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("robomaster_navigation")
    return LaunchDescription(
        [
            DeclareLaunchArgument("vocab", description="Absolute path to orb_vocab.fbow"),
            DeclareLaunchArgument("log_level", default_value="info"),
            DeclareLaunchArgument("mask", default_value=share + "/config/camera_mask.png"),
            Node(
                package="robomaster_navigation",
                executable="landmark_filter.py",
                name="landmark_filter",
                parameters=[share + "/config/landmark_filter.yaml"],
                output="screen",
            ),
            Node(
                package="stella_vslam_ros",
                executable="run_slam",
                name="visual_slam",
                arguments=[
                    "-v",
                    LaunchConfiguration("vocab"),
                    "-c",
                    share + "/config/stella_camera.yaml",
                    "--mask",
                    LaunchConfiguration("mask"),
                    "--viewer",
                    "none",
                    "--log-level",
                    LaunchConfiguration("log_level"),
                ],
                parameters=[
                    {
                        "use_sim_time": True,
                        "publish_tf": False,
                        "map_frame": "visual_map",
                        "camera_frame": "camera_link",
                        "encoding": "rgb8",
                    }
                ],
                output="screen",
            ),
        ]
    )

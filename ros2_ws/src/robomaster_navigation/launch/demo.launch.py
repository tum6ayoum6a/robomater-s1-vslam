"""RGB/ToF simulator, masked SLAM and optional wheel/IMU metric alignment."""

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    nav = get_package_share_directory("robomaster_navigation")
    sim = get_package_share_directory("robomaster_sim")
    return LaunchDescription(
        [
            DeclareLaunchArgument("navigation", default_value="false"),
            DeclareLaunchArgument("camera_map", default_value="true"),
            DeclareLaunchArgument("tof_mapping", default_value="false"),
            DeclareLaunchArgument("perception_device", default_value="auto"),
            DeclareLaunchArgument("vslam", default_value="false"),
            DeclareLaunchArgument("metric", default_value="false"),
            DeclareLaunchArgument("bootstrap", default_value="false"),
            DeclareLaunchArgument("vocab", default_value=""),
            DeclareLaunchArgument("gui", default_value="false"),
            DeclareLaunchArgument("world", default_value=sim + "/worlds/room.sdf"),
            DeclareLaunchArgument("rviz", default_value="true"),
            DeclareLaunchArgument("software_rendering", default_value="false"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(sim + "/launch/sim.launch.py"),
                launch_arguments={
                    "gui": LaunchConfiguration("gui"),
                    "world": LaunchConfiguration("world"),
                    "metric": LaunchConfiguration("metric"),
                    "software_rendering": LaunchConfiguration("software_rendering"),
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(nav + "/launch/sensor_navigation.launch.py"),
                launch_arguments={
                    "camera_map": LaunchConfiguration("camera_map"),
                    "tof_mapping": LaunchConfiguration("tof_mapping"),
                    "perception_device": LaunchConfiguration("perception_device"),
                }.items(),
                condition=IfCondition(LaunchConfiguration("navigation")),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(nav + "/launch/stella.launch.py"),
                launch_arguments={"vocab": LaunchConfiguration("vocab")}.items(),
                condition=IfCondition(LaunchConfiguration("vslam")),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(nav + "/launch/localization.launch.py"),
                condition=IfCondition(LaunchConfiguration("metric")),
            ),
            Node(
                package="robomaster_navigation",
                executable="bootstrap_slam.py",
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(
                    PythonExpression(
                        [
                            "'",
                            LaunchConfiguration("bootstrap"),
                            "' == 'true' and '",
                            LaunchConfiguration("metric"),
                            "' == 'true'",
                        ]
                    )
                ),
                output="screen",
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                parameters=[{"use_sim_time": True}],
                arguments=[
                    "-d",
                    PythonExpression(
                        [
                            "'" + nav + "/config/metric.rviz' if '",
                            LaunchConfiguration("metric"),
                            "' == 'true' else '" + nav + "/config/vslam.rviz' if '",
                            LaunchConfiguration("vslam"),
                            "' == 'true' else '" + nav + "/config/demo.rviz'",
                        ]
                    ),
                    "-f",
                    PythonExpression(
                        [
                            "'odom' if '",
                            LaunchConfiguration("metric"),
                            "' == 'true' else 'visual_map' if '",
                            LaunchConfiguration("vslam"),
                            "' == 'true' else ('map' if '",
                            LaunchConfiguration("navigation"),
                            "' == 'true' else 'odom')",
                        ]
                    ),
                ],
                condition=IfCondition(LaunchConfiguration("rviz")),
                output="screen",
            ),
        ]
    )

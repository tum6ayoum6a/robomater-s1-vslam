"""Retired: virtual 360-degree lidar is excluded from the monocular project."""


def generate_launch_description():
    raise RuntimeError(
        "360-degree virtual lidar removed. Camera+ToF navigation is not implemented; use demo.launch.py vslam:=true."
    )

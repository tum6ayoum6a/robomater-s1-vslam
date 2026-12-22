#!/usr/bin/env python3
"""Render the preserved pose and gyro comparisons without ROS or Gazebo."""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/robomaster-tracking-report-mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


def main():
    root = Path(__file__).resolve().parent
    data = np.load(root / "trajectories.npz")
    truth = data["ground_truth_odom"]
    ty = np.unwrap(Rotation.from_quat(truth[:, 4:8]).as_euler("xyz")[:, 2])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    anchor = json.loads((root / "analysis.json").read_text())["first_usable_ros_s"]
    for key, label in [("odom", "Recorded EKF"), ("visual_slam_camera_pose", "Live stella")]:
        a = data[key]
        y = np.unwrap(Rotation.from_quat(a[:, 4:8]).as_euler("xyz")[:, 2])
        ref = np.interp(a[:, 0], truth[:, 0], ty)
        i = int(np.argmin(abs(a[:, 0] - anchor))) if key != "odom" else 0
        error = np.degrees(
            np.arctan2(np.sin(y - ref - y[i] + ref[i]), np.cos(y - ref - y[i] + ref[i]))
        )
        axes[0].plot(a[:, 0], error, label=label)
    a = np.load(root / "replay-camera/camera_poses.npz")["poses"]
    y = np.unwrap(Rotation.from_quat(a[:, 4:8]).as_euler("xyz")[:, 2])
    ref = np.interp(a[:, 0], truth[:, 0], ty)
    error = np.degrees(np.arctan2(np.sin(y - ref - y[0] + ref[0]), np.cos(y - ref - y[0] + ref[0])))
    axes[0].plot(a[:, 0], error, label="Camera replay, no Gazebo", alpha=0.8)
    gyro = np.load(root / "imu-bias-fix.npz")
    for key, label in [
        ("recorded_processed", "Recorded gyro processing"),
        ("fixed_processed", "Fixed gyro processing"),
    ]:
        a = gyro[key]
        axes[1].plot(a[:, 0], a[:, 1], label=label)
    axes[0].set(
        title="Heading vs withheld ground truth",
        xlabel="Simulation time (s)",
        ylabel="Heading error (degrees)",
    )
    axes[1].set(
        title="Recorded raw IMU reprocessed offline",
        xlabel="Simulation time (s)",
        ylabel="Integrated wz error (degrees)",
    )
    for ax in axes:
        ax.grid()
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

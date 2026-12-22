#!/usr/bin/env python3
"""Render recorded trajectories; no simulation, ROS or live processes required."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/robomaster-ekf-mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    for folder in root.iterdir():
        if not folder.is_dir() or not (folder / "samples.npz").exists():
            continue
        samples = np.load(folder / "samples.npz")
        truth = samples["truth"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for key in ("truth", "wheel", "baseline", "candidate"):
            a = samples[key]
            t = a[:, 0] - truth[0, 0]
            ref = np.column_stack([np.interp(a[:, 0], truth[:, 0], truth[:, i]) for i in (1, 2)])
            yaw = np.interp(a[:, 0], truth[:, 0], np.unwrap(truth[:, 3]))
            yaw_error = np.arctan2(np.sin(a[:, 3] - yaw), np.cos(a[:, 3] - yaw))
            axes[0].plot(a[:, 1], a[:, 2], label=key)
            axes[1].plot(t, np.degrees(yaw_error), label=key)
            axes[2].plot(t, np.linalg.norm(a[:, 1:3] - ref, axis=1), label=key)
        axes[0].set(xlabel="x (m)", ylabel="y (m)", title="Trajectory")
        axes[0].axis("equal")
        axes[1].set(
            xlabel="Simulation time (s)", ylabel="Yaw error (degrees)", title="Heading error"
        )
        axes[2].set(
            xlabel="Simulation time (s)", ylabel="Position error (m)", title="Position error"
        )
        for ax in axes:
            ax.grid()
            ax.legend()
        fig.suptitle(folder.name + " — truth withheld from estimators")
        fig.tight_layout()
        fig.savefig(folder / "comparison.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    main()

"""Render the recorded camera-map acceptance evidence; no simulator inputs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.spatial import cKDTree

plt.switch_backend("Agg")

root = Path(__file__).resolve().parent
report = json.loads((root / "report.json").read_text())
before = np.load(root / "camera-map-before-goal.npz")
after = np.load(root / "final.npz")
a = report["map_from_odom_before_goal"]["yaw_rad"]
r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
t = report["map_from_odom_before_goal"]["translation_xy"]
manual = before["trace"] @ r.T + t
navigation = after["trace"][len(before["trace"]) - 1 :] @ r.T + t
goal = np.array(report["goal_map_xy"])
grid = before["grid"]
y, x = np.mgrid[: grid.shape[0], : grid.shape[1]]
xy = np.column_stack([-10 + (x.ravel() + 0.5) * 0.05, -10 + (y.ravel() + 0.5) * 0.05])
new = (cKDTree(manual).query(xy)[0] > 0.30).reshape(grid.shape) & (grid == 0)
colors = np.where(grid < 0, 0, np.where(grid == 0, 1, 2))
colors[new] = 3
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
ax = axes[0]
ax.imshow(
    colors,
    origin="lower",
    extent=(-10, 10, -10, 10),
    cmap=ListedColormap(["#909090", "white", "black", "#a9e7b1"]),
    vmin=0,
    vmax=3,
    interpolation="nearest",
)
ax.plot(*manual.T, color="#d97821", lw=1.2, label="Manual survey")
ax.plot(*navigation.T, color="#1266d4", lw=2.5, label="Nav2")
ax.scatter(*goal, c="#e12c2c", s=100, marker="*", label="Goal", zorder=4)
ax.set_xlim(manual[:, 0].min() - 0.4, max(goal[0], manual[:, 0].max()) + 0.5)
ax.set_ylim(min(manual[:, 1].min(), goal[1]) - 0.45, max(manual[:, 1].max(), goal[1]) + 0.45)
ax.set_xlabel("map x (m)")
ax.set_ylabel("map y (m)")
ax.set_aspect("equal")
handles, labels = ax.get_legend_handles_labels()
handles.append(Patch(color="#a9e7b1"))
labels.append("Camera-only free")
ax.legend(handles, labels, fontsize=8, loc="upper left")
ax.set_title(f"Before navigation: {report['camera_only_free_cells_before_goal']} camera-only cells")
rgb = before["rgb"].reshape(480, 640, 3).copy()
mask = before["floor"] > 0
rgb[mask] = (rgb[mask] * 0.35 + np.array([0, 145, 0])).astype(np.uint8)
axes[1].imshow(rgb)
axes[1].axis("off")
axes[1].set_title("Latest positive floor evidence (green)")
fig.suptitle(
    f"Gazebo RGB + stella + scalar ToF + IMU/wheels | Nav2 succeeded, map-frame goal error {report['goal_error_m']:.3f} m",
    fontsize=11,
)
fig.savefig(root / "camera-map-navigation.png", dpi=150)
plt.close(fig)

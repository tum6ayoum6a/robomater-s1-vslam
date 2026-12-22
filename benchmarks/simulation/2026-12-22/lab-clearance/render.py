"""Recreate the passage plan from the classroom geometry and saved valid trace."""

import gzip
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "ros2_ws/tools"))
from lab_clearance_geometry import Clearance  # noqa: E402

p = Path(__file__).resolve().parent
c = Clearance(ROOT)
fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=True)
for name, poly in c.obstacles:
    x, y = poly.exterior.xy
    ax.fill(x, y, color="#8d969e", alpha=0.8)
ax.add_patch(Rectangle((-1.2, -0.6), 2.4, 1.2, fill=False, edgecolor="#a88052", ls="--"))
ax.text(0, 0, "Центральный стол", ha="center", va="center", fontsize=9, color="#80603d")
route = np.array([[-2.4, -1.115], [2.55, -1.115], [2.55, 1.115], [-2.4, 1.115], [-2.4, -1.115]])
ax.plot(*route.T, "--", color="#238546", lw=2, label="Расчётный маршрут")
with gzip.open(p / "clearance-report.json.gz", "rt") as f:
    r = json.load(f)
trace = r["trace"]
ax.plot(
    [s["x"] for s in trace],
    [s["y"] for s in trace],
    color="#2b77c0",
    lw=2,
    label="Фактическая траектория Gazebo",
)
poly = c.at(0, 1.115, 0)
x, y = poly.exterior.xy
ax.fill(x, y, color="#d45444", alpha=0.8)
ax.annotate(
    "Ширина модели: 0,42 м\nЗапас по прямой: ≈0,11 м",
    (0, 1.115),
    xytext=(-1, 2.5),
    arrowprops=dict(arrowstyle="->"),
    ha="center",
)
ax.set(
    xlim=(-4.25, 4.25),
    ylim=(-2.3, 3),
    xlabel="x, м",
    ylabel="y, м",
    title="Проходимость кабинета 8 × 4 м: коллизии мебели на высоте робота",
)
ax.set_aspect("equal")
ax.grid(alpha=0.15)
ax.legend(loc="lower left", fontsize=9)
fig.savefig(p / "clearance-plan.png", dpi=160)
summary = dict(
    dimensions=c.dimensions(),
    straight_aisle_min_clearance_m=min(
        c.measure(x, y, 0)["clearance_m"]
        for y in [-1.115, 1.115]
        for x in np.linspace(-2.4, 2.55, 200)
    ),
    turn_min_clearance_m=min(
        c.measure(0, 1.115, a)["clearance_m"] for a in np.linspace(0, np.pi / 2, 181)
    ),
)
(p / "geometry.json").write_text(json.dumps(summary, indent=2) + "\n")

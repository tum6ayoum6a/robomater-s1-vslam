from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

p = Path(__file__).resolve().parent
saved = np.load(p / "maps.npz")
grids = saved["grids"]
trace = saved["trace"]
ys, xs = np.where(np.any(np.array(grids) != -1, axis=0))
xlim = (-10 + xs.min() * 0.05 - 0.3, -10 + (xs.max() + 1) * 0.05 + 0.3)
ylim = (-10 + ys.min() * 0.05 - 0.3, -10 + (ys.max() + 1) * 0.05 + 0.3)
cmap = ListedColormap(["#8b9194", "#ffffff", "#151515"])
norm = BoundaryNorm([-1.5, -0.5, 50, 101], 3)
fig, axs = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
for ax, g, title in zip(
    axs, [grids[0], grids[-1]], ["До длительного заезда", "После трёх циклов движения и поворотов"]
):
    ax.imshow(
        g, origin="lower", extent=(-10, 10, -10, 10), cmap=cmap, norm=norm, interpolation="nearest"
    )
    ax.set(xlim=xlim, ylim=ylim, title=title, xlabel="x, м", ylabel="y, м")
    ax.set_aspect("equal")
    ax.grid(alpha=0.18)
axs[-1].plot(trace[:, 0], trace[:, 1], color="#2186d2", lw=1, label="Траектория колесной одометрии")
axs[-1].scatter(*trace[-1], c="#ef5c32", s=30)
axs[0].legend(
    handles=[
        Patch(color="#151515", label="Препятствие"),
        Patch(facecolor="white", edgecolor="gray", label="Свободно"),
        Patch(color="#8b9194", label="Неизвестно"),
    ],
    loc="upper left",
    fontsize=8,
)
axs[-1].legend(loc="upper left", fontsize=8)
fig.suptitle("Карта камеры: ToF исключён из картографирования", fontsize=15)
fig.savefig(p / "map-comparison.png", dpi=160)
plt.close(fig)

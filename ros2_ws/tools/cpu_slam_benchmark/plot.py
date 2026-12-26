#!/usr/bin/env python3
"""Standalone figure from completed benchmark summaries, no live processes."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    records = json.loads((args.report / "summary.json").read_text())
    groups = [(a, r) for r in ("640x360", "1280x720") for a in ("stella", "orb3")]
    labels = [f"{'stella' if a == 'stella' else 'ORB-SLAM3'}\n{r}" for a, r in groups]
    colors = ["#298c8c" if a == "stella" else "#d5772c" for a, _ in groups]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    settings = [
        ("latency_mean_ms", "Mean frame call, ms"),
        ("latency_p95_ms", "P95 frame call, ms"),
        ("cpu_percent_one_core", "Process CPU, % (100 = one core)"),
    ]
    for ax, (key, title) in zip(axes, settings):
        for index, (algorithm, resolution) in enumerate(groups):
            values = [
                r[key]
                for r in records
                if r["algorithm"] == algorithm
                and r["resolution"] == resolution
                and r["mode"] == "paced"
            ]
            median = float(np.median(values))
            ax.bar(index, median, color=colors[index], width=0.65)
            ax.errorbar(
                index,
                median,
                yerr=[[median - min(values)], [max(values) - median]],
                color="#333333",
                capsize=4,
                linewidth=1.2,
            )
            ax.text(index, median, f"{median:.1f}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].axhline(
        1000 / 30, color="#aa3333", linestyle="--", linewidth=1, label="30 Hz frame budget"
    )
    axes[1].legend(fontsize=8)
    fig.suptitle(
        "CPU-only monocular SLAM | i5-12450H, 4 P-cores | synthetic room, 30 Hz\n"
        "Median of 3 runs; whiskers show run range. No ROS / Gazebo / viewer.",
        fontsize=12,
    )
    fig.savefig(args.report / "cpu-comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()

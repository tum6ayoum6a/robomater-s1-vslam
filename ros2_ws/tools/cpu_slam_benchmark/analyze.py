#!/usr/bin/env python3
"""Summarize latency together with tracking coverage; never rank failed runs as wins."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def alignment_error(points, truth):
    """Sim(3) aligns online poses, not final optimized keyframes; diagnostic only."""
    x = points - points.mean(axis=0)
    y = truth - truth.mean(axis=0)
    u, s, vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.ones(3)
    sign[-1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag(sign) @ vt
    scale = float((s * sign).sum() / np.mean(np.sum(x * x, axis=1)))
    residual = scale * x @ rotation.T - y
    distance = np.linalg.norm(residual, axis=1)
    return dict(
        sim3_online_ate_rmse_m=float(np.sqrt(np.mean(distance**2))),
        sim3_online_ate_p95_m=float(np.percentile(distance, 95)),
        scale_to_m=scale,
    )


def summarize(prefix, truth):
    stats = json.loads(prefix.with_suffix(".json").read_text())
    rows = list(csv.DictReader(prefix.with_suffix(".csv").open()))

    def values(name):
        return np.array([float(r[name]) for r in rows])

    latency = values("tracking_ms")
    valid = values("valid").astype(bool)
    first = int(np.flatnonzero(valid)[0]) if valid.any() else None
    start = first if first is not None else 0
    tracked = latency[valid]
    name = prefix.name.split("-")
    stats.update(
        algorithm=name[0],
        resolution=name[1],
        mode=name[2],
        repeat=int(name[3]),
        tracking_fraction_all=float(valid.mean()),
        tracking_fraction_after_init=float(valid[start:].mean()),
        first_tracking_frame=first,
        losses_after_init=int(np.count_nonzero(valid[start:-1] & ~valid[start + 1 :])),
        mean_keypoints=float(values("keypoints").mean()),
        latency_mean_ms=float(latency.mean()),
        latency_median_ms=float(np.median(latency)),
        latency_p95_ms=float(np.percentile(latency, 95)),
        latency_p99_ms=float(np.percentile(latency, 99)),
        latency_max_ms=float(latency.max()),
        tracking_only_mean_ms=float(tracked.mean()) if len(tracked) else None,
        tracking_only_p95_ms=float(np.percentile(tracked, 95)) if len(tracked) else None,
        calls_over_33ms_fraction=float((latency > 1000 / 30).mean()),
        input_throughput_fps=stats["frames"] / stats["input_wall_s"],
        total_throughput_with_drain_fps=stats["frames"] / stats["total_wall_s"],
        cpu_percent_one_core=100 * stats["input_cpu_s"] / stats["input_wall_s"],
        peak_rss_mib=stats["peak_rss_kib"] / 1024,
        estimated_peak_minus_input_mib=(
            stats["peak_rss_kib"] * 1024 - stats["preloaded_grayscale_bytes"]
        )
        / 1024**2,
    )
    if stats["paced"]:
        stats.update(
            finish_lateness_p95_ms=float(np.percentile(values("finish_lateness_ms"), 95)),
            finish_lateness_max_ms=float(values("finish_lateness_ms").max()),
            end_lateness_ms=float(values("finish_lateness_ms")[-1]),
        )
    thermal_path = prefix.with_suffix(".thermal.json")
    if thermal_path.exists():
        thermal = json.loads(thermal_path.read_text())
        package_deltas = [
            int(value) - int(thermal["before"].get(key, value))
            for key, value in thermal["after"].items()
            if key.endswith("/package_throttle_count")
        ]
        stats["package_throttle_counter_delta_max"] = max(package_deltas, default=0)
    if valid.sum() >= 20:
        points = np.column_stack([values(k) for k in ("x", "y", "z")])[valid]
        stats.update(alignment_error(points, truth[: len(rows), 1:4][valid]))
    steady = values("t") >= 2.0
    if steady.any():
        stats.update(
            steady_after_2s_tracking_fraction=float(valid[steady].mean()),
            steady_after_2s_latency_mean_ms=float(latency[steady].mean()),
            steady_after_2s_latency_p95_ms=float(np.percentile(latency[steady], 95)),
            steady_after_2s_mean_keypoints=float(values("keypoints")[steady].mean()),
        )
        good = steady & valid
        if good.sum() >= 20:
            points = np.column_stack([values(k) for k in ("x", "y", "z")])[good]
            stats.update(
                {
                    "steady_after_2s_" + key: value
                    for key, value in alignment_error(points, truth[: len(rows), 1:4][good]).items()
                }
            )
    stats["valid_performance_sample"] = (
        stats["tracking_fraction_after_init"] >= 0.95 and first is not None and first < 90
    )
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--labels", nargs="+", default=["paced", "throughput"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    truth = np.loadtxt(args.work / "dataset/truth.csv", delimiter=",", skiprows=1)
    results = []
    for label in args.labels:
        for path in sorted((args.work / "results" / label).glob("*.csv")):
            if path.with_suffix(".json").exists():
                results.append(summarize(path.with_suffix(""), truth))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    if not results:
        raise RuntimeError("No completed runs")
    columns = sorted({key for r in results for key in r})
    with (args.output / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    lines = [
        "| Algorithm | Resolution | Mode | Runs | Mean call ms | P95 ms | CPU %¹ | Tracking² |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for algorithm in ("stella", "orb3"):
        for resolution in ("640x360", "1280x720"):
            for mode in ("paced", "throughput"):
                group = [
                    r
                    for r in results
                    if (r["algorithm"], r["resolution"], r["mode"]) == (algorithm, resolution, mode)
                ]
                if not group:
                    continue

                def median(key):
                    return float(np.median([r[key] for r in group]))

                lines.append(
                    f"| {algorithm} | {resolution} | {mode} | {len(group)} | "
                    f"{median('latency_mean_ms'):.2f} | {median('latency_p95_ms'):.2f} | "
                    f"{median('cpu_percent_one_core'):.0f} | {100 * median('tracking_fraction_after_init'):.1f}% |"
                )
    lines += [
        "",
        "¹ 100% = one logical CPU fully busy. Values are medians across repetitions.",
        "² Fraction of frames in Tracking after first successful initialization.",
        "",
        "See summary.json for maximum latency, startup, shutdown drain, input RAM and trajectory diagnostics.",
    ]
    (args.output / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Score time-aligned EKF and sensor samples against withheld Gazebo truth."""

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / os.environ.get("ROBOMASTER_EKF_OUTPUT", "ekf-check")


def main():
    samples = np.load(OUT / "samples.npz")
    phases = json.loads((OUT / "phases.json").read_text())

    def clean(key):
        a = samples[key]
        _, idx = np.unique(a[:, 0], return_index=True)
        a = a[np.sort(idx)]
        a[:, 3] = np.unwrap(a[:, 3])
        return a

    truth = clean("truth")
    results = []
    for phase in phases:
        # Trim transitions; interpolate truth to each estimator's measurement time.
        item = dict(phase=phase["name"], estimates={})
        for key in ("wheel", "baseline", "candidate"):
            a = clean(key)
            a = a[(a[:, 0] >= phase["start"] + 0.5) & (a[:, 0] <= phase["end"])]
            if not len(a):
                continue
            ref = np.column_stack(
                [np.interp(a[:, 0], truth[:, 0], truth[:, i]) for i in range(1, 4)]
            )
            # EKF starts at the origin, as do ground-truth/wheel publishers here.
            error = a[:, 1:4] - ref
            error[:, 2] = np.arctan2(np.sin(error[:, 2]), np.cos(error[:, 2]))
            item["estimates"][key] = dict(
                position_rmse_m=float(np.sqrt(np.mean(np.sum(error[:, :2] ** 2, axis=1)))),
                yaw_rmse_deg=float(np.degrees(np.sqrt(np.mean(error[:, 2] ** 2)))),
                final_position_error_m=float(np.linalg.norm(error[-1, :2])),
                final_yaw_error_deg=float(np.degrees(error[-1, 2])),
            )
        results.append(item)
    report = dict(phases=results)
    wheel = clean("wheel")
    raw_imu = samples["imu"]
    residual = wheel[:, 6] - np.interp(wheel[:, 0], raw_imu[:, 0], raw_imu[:, 1])
    report["wheel_gyro_consistency"] = {}
    for phase in phases:
        mask = (wheel[:, 0] >= phase["start"] + 0.5) & (wheel[:, 0] <= phase["end"])
        values = np.abs(residual[mask])
        report["wheel_gyro_consistency"][phase["name"]] = dict(
            p95_rad_s=float(np.percentile(values, 95)), max_rad_s=float(values.max())
        )
    # Gyro residual uses central 0.1s finite-difference yaw rate, avoiding 30Hz quantization.
    imu = samples["imu"]
    t = imu[:, 0]
    valid = (t > truth[0, 0] + 0.1) & (t < truth[-1, 0] - 0.1)
    t = t[valid]
    gyro = imu[valid, 1]
    ref = (
        np.interp(t + 0.05, truth[:, 0], truth[:, 3])
        - np.interp(t - 0.05, truth[:, 0], truth[:, 3])
    ) / 0.1
    report["gyro_error"] = dict(
        bias_rad_s=float(np.mean(gyro - ref)), rmse_rad_s=float(np.sqrt(np.mean((gyro - ref) ** 2)))
    )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

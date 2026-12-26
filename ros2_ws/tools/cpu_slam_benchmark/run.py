#!/usr/bin/env python3
"""Run the same preloaded frames with equal CPU affinity and archive raw timings."""

import argparse
import fcntl
import json
import os
import platform
import subprocess
import time
from pathlib import Path


def thermal_snapshot():
    paths = list(Path("/sys/class/thermal").glob("thermal_zone*/temp"))
    paths += list(Path("/sys/devices/system/cpu").glob("cpu*/thermal_throttle/*_throttle_count"))
    paths += list(Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/scaling_governor"))
    result = {}
    for path in paths:
        try:
            result[str(path)] = path.read_text().strip()
        except OSError:
            pass
    return result


def configs(directory, width, height):
    focal = width / 2
    common = dict(width=width, height=height, focal=focal)
    stella = directory / f"stella-{width}x{height}.yaml"
    stella.write_text(f"""Camera:
  name: CPU synthetic benchmark
  setup: monocular
  model: perspective
  fx: {focal}
  fy: {focal}
  cx: {width / 2}
  cy: {height / 2}
  k1: 0.0
  k2: 0.0
  p1: 0.0
  p2: 0.0
  k3: 0.0
  fps: 30.0
  cols: {width}
  rows: {height}
  color_order: Gray
Preprocessing:
  min_size: {int(480 * (width / 640) ** 2)}
Feature:
  name: ORB benchmark
  scale_factor: 1.2
  num_levels: 8
  ini_fast_threshold: 20
  min_fast_threshold: 7
""")
    orb = directory / f"orb3-{width}x{height}.yaml"
    orb.write_text(f"""%YAML:1.0
Camera.type: "PinHole"
Camera.fx: {focal}
Camera.fy: {focal}
Camera.cx: {width / 2}
Camera.cy: {height / 2}
Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0
Camera.k3: 0.0
Camera.width: {width}
Camera.height: {height}
Camera.fps: 30.0
Camera.RGB: 0
ORBextractor.nFeatures: 2000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
""")
    return stella, orb, common


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--frames", type=int, default=600)
    p.add_argument("--mode", choices=("paced", "throughput"), default="paced")
    p.add_argument("--cpus", default="0,2,4,6")
    p.add_argument("--only", choices=("stella", "orb3"))
    p.add_argument("--resolution", choices=("640x360", "1280x720"))
    p.add_argument("--label", default="main")
    args = p.parse_args()
    lock = open(f"/tmp/robomaster-resource-{os.getuid()}.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another RoboMaster demo/build/benchmark is running")
    root = Path(__file__).resolve().parents[3]
    work = args.work.resolve()
    output = work / "results" / args.label
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        OPENCV_OPENCL_RUNTIME="disabled",
    )
    # Existing installed stella, g2o and FBoW must resolve without ROS processes.
    paths = [
        root / "ros2_ws/install/fbow_vendor/lib",
        root / "ros2_ws/install/stella_vslam/lib",
        root / "ros2_ws/vendor/opt/ros/jazzy/lib/x86_64-linux-gnu",
        root / "ros2_ws/vendor/opt/ros/jazzy/lib",
        work / "build/pangolin06/src",
        work / "vendor/ORB_SLAM3/lib",
        work / "vendor/ORB_SLAM3/Thirdparty/DBoW2/lib",
        work / "vendor/ORB_SLAM3/Thirdparty/g2o/lib",
    ]
    env["LD_LIBRARY_PATH"] = ":".join(map(str, paths))
    metadata = dict(
        platform=platform.platform(),
        cpus=args.cpus,
        opencv_threads=1,
        omp_threads=1,
        mode=args.mode,
        frames=args.frames,
        renderer_concurrent=False,
        ros=False,
        gazebo=False,
        viewer=False,
        imu=False,
        started_unix_s=time.time(),
        lscpu=subprocess.check_output(["lscpu"], text=True),
        stella_commit=subprocess.check_output(
            ["git", "-C", str(root / "ros2_ws/src/external/stella_vslam"), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        orb3_commit=subprocess.check_output(
            ["git", "-C", str(work / "vendor/ORB_SLAM3"), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    metadata["thermal_before"] = thermal_snapshot()
    (output / "environment.json").write_text(json.dumps(metadata, indent=2))
    for repeat in range(args.repeat):
        # Alternate order to reduce a simple warm/cool ordering bias.
        algorithms = ["stella", "orb3"] if repeat % 2 == 0 else ["orb3", "stella"]
        resolutions = [(640, 360), (1280, 720)] if repeat % 2 == 0 else [(1280, 720), (640, 360)]
        for width, height in resolutions:
            resolution = f"{width}x{height}"
            if args.resolution and resolution != args.resolution:
                continue
            stella, orb, _ = configs(output, width, height)
            for algorithm in algorithms:
                if args.only and args.only != algorithm:
                    continue
                prefix = output / f"{algorithm}-{resolution}-{args.mode}-{repeat}"
                if prefix.with_suffix(".json").exists():
                    raise RuntimeError(f"Refusing to overwrite {prefix}")
                vocab = (
                    root / "ros2_ws/assets/orb_vocab.fbow"
                    if algorithm == "stella"
                    else work / "vendor/ORB_SLAM3/Vocabulary/ORBvoc.txt"
                )
                cmd = [
                    "taskset",
                    "-c",
                    args.cpus,
                    str(work / "build/runner" / f"bench_{algorithm}"),
                    str(vocab),
                    str(stella if algorithm == "stella" else orb),
                    str(work / "dataset" / resolution),
                    str(args.frames),
                    str(prefix),
                    args.mode,
                    "30",
                ]
                print(f"Starting {prefix.name}", flush=True)
                prefix.with_suffix(".libraries.txt").write_text(
                    subprocess.check_output(
                        ["ldd", str(work / "build/runner" / f"bench_{algorithm}")],
                        env=env,
                        text=True,
                    )
                )
                before = thermal_snapshot()
                with prefix.with_suffix(".log").open("w") as log:
                    subprocess.run(
                        cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600
                    )
                prefix.with_suffix(".thermal.json").write_text(
                    json.dumps(dict(before=before, after=thermal_snapshot()), indent=2)
                )
                print(f"Finished {prefix.name}", flush=True)
                time.sleep(3)


if __name__ == "__main__":
    main()

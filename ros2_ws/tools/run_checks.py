#!/usr/bin/env python3
"""Own every simulator process; stop all children on success, failure, timeout or Ctrl+C."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["sensors", "stella", "navigation"])
    parser.add_argument(
        "--interactive", action="store_true", help="Test stella with RViz, without Gazebo GUI"
    )
    parser.add_argument(
        "--metric", action="store_true", help="Check wheel/IMU EKF and visual metric alignment"
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Test optional startup motion instead of checker driving",
    )
    args = parser.parse_args()
    if args.phase == "navigation":
        parser.error("Use ./ros2_ws/tools/check.sh navigation for the sensor-only navigation test")
    if args.bootstrap and not args.metric:
        parser.error("--bootstrap requires --metric")
    if args.metric and args.phase != "stella":
        parser.error("--metric requires stella")
    if args.interactive and args.phase != "stella":
        parser.error("--interactive requires stella")
    workspace = Path(__file__).resolve().parents[1]
    os.chdir(workspace.parent)
    output = workspace.parent / "artifacts" / ("check-" + args.phase)
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = "61"
    env["GZ_PARTITION"] = "robomaster_test_" + str(os.getpid())
    env["ROS_LOG_DIR"] = str(output / "ros_logs")
    cpu_samples = []
    cpu_previous = {}
    ticks = os.sysconf("SC_CLK_TCK")

    def sample_stella():
        now = time.monotonic()
        for proc in Path("/proc").glob("[0-9]*"):
            try:
                if (proc / "comm").read_text().strip() != "run_slam":
                    continue
                fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
                seconds = (int(fields[11]) + int(fields[12])) / ticks
                pid = int(proc.name)
                previous = cpu_previous.get(pid)
                if previous:
                    cpu_samples.append(
                        {
                            "monotonic_s": now,
                            "pid": pid,
                            "cpu_percent_one_core": 100
                            * (seconds - previous[1])
                            / (now - previous[0]),
                        }
                    )
                cpu_previous[pid] = (now, seconds)
            except (OSError, ValueError, IndexError):
                continue

    children = []
    logs = []

    def launch(name, command):
        log = (output / (name + ".log")).open("w")
        logs.append(log)
        child = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        children.append(child)
        return child

    try:
        launch(
            "gazebo",
            (
                [
                    "ros2",
                    "launch",
                    "robomaster_navigation",
                    "demo.launch.py",
                    "gui:=false",
                    "rviz:=" + str(args.interactive).lower(),
                    "metric:=" + str(args.metric).lower(),
                    "bootstrap:=" + str(args.bootstrap).lower(),
                    "vslam:=true",
                    "vocab:=" + str(workspace / "assets/orb_vocab.fbow"),
                ]
                if args.interactive or args.metric
                else [
                    "ros2",
                    "launch",
                    "robomaster_sim",
                    "sim.launch.py",
                    "gui:=false",
                    "software_rendering:=true",
                ]
            ),
        )
        if args.phase == "stella" and not (args.interactive or args.metric):
            launch(
                "stella",
                [
                    "ros2",
                    "launch",
                    "robomaster_navigation",
                    "stella.launch.py",
                    "vocab:=" + str(workspace / "assets/orb_vocab.fbow"),
                    "log_level:=debug",
                ],
            )
        elif args.phase == "navigation":
            launch(
                "nav2",
                ["ros2", "launch", "robomaster_navigation", "diagnostic_navigation.launch.py"],
            )
        time.sleep(3)
        checker = {
            "sensors": ["ros2", "run", "robomaster_sim", "check_sim.py", "--output", str(output)],
            "stella": ["ros2", "run", "robomaster_navigation", "check_stella.py"],
            "navigation": ["ros2", "run", "robomaster_navigation", "check_navigation.py"],
        }[args.phase]
        if args.metric:
            checker.append("--metric")
        if args.bootstrap:
            checker.append("--bootstrap")
        check = launch("check", checker)
        deadline = time.monotonic() + 900
        while check.poll() is None:
            if args.phase == "stella":
                sample_stella()
            for child in children[:-1]:
                if child.poll() is not None:
                    raise RuntimeError("Stack process exited; see " + str(output))
            if time.monotonic() > deadline:
                raise RuntimeError("Whole-stack timeout")
            time.sleep(0.5)
        if check.returncode:
            raise RuntimeError("Check failed; see " + str(output / "check.log"))
        print("PASS: " + args.phase + "; logs: " + str(output))
    finally:
        for child in reversed(children):
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGINT)
        deadline = time.monotonic() + 12
        for child in reversed(children):
            try:
                child.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        if cpu_samples:
            (output / "stella-cpu-samples.json").write_text(
                json.dumps(cpu_samples, indent=2) + "\n"
            )
        for log in logs:
            log.close()
        # Record measured peak of the whole cgroup, not an estimate per process.
        try:
            group = Path("/proc/self/cgroup").read_text().split("0::", 1)[1].strip()
            cgroup = Path("/sys/fs/cgroup") / group.lstrip("/")
            metrics = {
                name: (cgroup / name).read_text().strip()
                for name in ["memory.peak", "memory.max", "memory.swap.max", "cpu.max"]
            }
            (output / "resources.json").write_text(json.dumps(metrics, indent=2) + "\n")
        except (OSError, IndexError):
            pass


if __name__ == "__main__":
    main()

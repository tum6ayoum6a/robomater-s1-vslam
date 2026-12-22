#!/usr/bin/env python3
"""Record a bounded, isolated Gazebo survey for offline tracking diagnosis."""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[2]
TOPICS = [
    "/clock",
    "/cmd_vel",
    "/sim/cmd_vel",
    "/wheel/odometry",
    "/imu/data",
    "/odom",
    "/ground_truth/odom",
    "/joint_states",
    "/tf",
    "/tf_static",
    "/camera/image_raw",
    "/camera/camera_info",
    "/visual_slam/debug_image",
    "/visual_slam/camera_pose",
    "/visual_slam/tracking_status",
    "/visual_slam/landmarks",
    "/visual_slam/landmarks_filtered",
    "/visual_slam/optimized_trajectory",
    "/visual_slam/relocalization_status",
    "/visual_slam/relocalize_camera_pose",
    "/localization/imu_input",
    "/localization/wheel_input",
    "/localization/inertial_status",
    "/localization/wheel_status",
    "/localization/status",
    "/localization/visual_pose_raw_metric",
    "/localization/visual_pose_metric",
    "/localization/landmarks_metric_raw",
    "/obstacles/map",
    "/obstacles/source_status",
    "/navigation/guard_status",
    "/navigation/goal_status",
]


def stop(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=25)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "69":
        raise SystemExit("Gazebo-only: requires isolated ROS_DOMAIN_ID=69")
    label = datetime.now(ZoneInfo("Europe/Moscow")).strftime("%Y%m%d-%H%M%S")
    out = ROOT / "artifacts" / ("tracking-capture-" + label)
    out.mkdir(parents=True)
    duration = float(os.environ.get("ROBOMASTER_CAPTURE_SECONDS", "900"))
    if not 60 <= duration <= 1800:
        raise ValueError("Capture duration must be 60..1800 wall seconds")
    overrides = {
        topic: dict(reliability="best_effort", durability="volatile", history="keep_last", depth=5)
        for topic in TOPICS
    }
    for topic in ["/imu/data", "/localization/imu_input", "/tf"]:
        overrides[topic]["depth"] = 200
    overrides["/clock"]["depth"] = 1000
    for topic in ["/camera/image_raw", "/visual_slam/debug_image"]:
        overrides[topic]["depth"] = 20
    for topic in ["/odom", "/wheel/odometry", "/ground_truth/odom", "/joint_states"]:
        overrides[topic]["depth"] = 100
    overrides["/tf_static"] = dict(
        reliability="reliable", durability="transient_local", history="keep_last", depth=20
    )
    for topic in [
        "/localization/status",
        "/visual_slam/landmarks",
        "/visual_slam/landmarks_filtered",
        "/localization/landmarks_metric_raw",
        "/obstacles/map",
    ]:
        overrides[topic]["durability"] = "transient_local"
    qos_path = out / "qos.yaml"
    qos_path.write_text(yaml.safe_dump(overrides))
    metadata = dict(
        started_local=label,
        ros_domain_id=69,
        wall_limit_s=duration,
        bag_limit_bytes=6 * 1024**3,
        topics=TOPICS,
        gui=False,
        truth="recorded for evaluation; never fused or used for steering",
        source_sha256={},
    )
    for relative in [
        "ros2_ws/tools/survey_robotics_lab.py",
        "ros2_ws/src/robomaster_navigation/scripts/metric_alignment.py",
        "ros2_ws/src/robomaster_navigation/scripts/localization_inputs.py",
    ]:
        metadata["source_sha256"][relative] = hashlib.sha256(
            (ROOT / relative).read_bytes()
        ).hexdigest()
    shutil.copy2(ROOT / "ros2_ws/tools/survey_robotics_lab.py", out / "survey_source.py")
    (out / "capture.json").write_text(json.dumps(metadata, indent=2))
    (ROOT / "artifacts/latest-tracking-capture.txt").write_text(str(out) + "\n")
    bag_log = (out / "recorder.log").open("w")
    survey_log = (out / "survey-console.log").open("w")
    recorder = survey = None
    started = time.monotonic()
    reason = "survey completed"
    try:
        recorder = subprocess.Popen(
            [
                "ros2",
                "bag",
                "record",
                "-s",
                "mcap",
                "-o",
                str(out / "bag"),
                "--use-sim-time",
                "--disable-keyboard-controls",
                "--max-cache-size",
                "33554432",
                "--max-bag-size",
                "536870912",
                "--qos-profile-overrides-path",
                str(qos_path),
                "--topics",
                *TOPICS,
            ],
            stdout=bag_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        env = dict(
            os.environ,
            ROBOMASTER_SURVEY_OUTPUT=out.name,
            ROBOMASTER_SURVEY_SECONDS=str(duration - 20),
        )
        survey = subprocess.Popen(
            [sys.executable, str(ROOT / "ros2_ws/tools/survey_robotics_lab.py")],
            env=env,
            stdout=survey_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        print(str(out), flush=True)
        while survey.poll() is None:
            if recorder.poll() is not None:
                reason = "recorder exited early"
                break
            if time.monotonic() - started > duration:
                reason = "wall time limit"
                break
            size = sum(p.stat().st_size for p in (out / "bag").glob("*") if p.is_file())
            if size > metadata["bag_limit_bytes"] or shutil.disk_usage(out).free < 6 * 1024**3:
                reason = "disk budget reached"
                break
            time.sleep(1)
    except BaseException as error:
        reason = type(error).__name__ + ": " + str(error)
    finally:
        stop(survey)
        stop(recorder)
        metadata.update(
            reason=reason,
            wall_s=time.monotonic() - started,
            survey_exit_code=None if survey is None else survey.returncode,
            recorder_exit_code=None if recorder is None else recorder.returncode,
        )
        (out / "capture.json").write_text(json.dumps(metadata, indent=2))
        bag_log.close()
        survey_log.close()
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()

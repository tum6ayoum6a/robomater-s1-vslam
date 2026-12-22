#!/usr/bin/env python3
"""Bounded Gazebo-only camera survey with local-odometry rollback; no GT SLAM input."""

import json
import math
import os
import signal
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from check_camera_navigation import Check
from lab_clearance_geometry import Clearance
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger


def wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "69":
        raise SystemExit("Gazebo-only: requires ROS_DOMAIN_ID=69")
    root = Path(__file__).resolve().parents[2]
    out = root / "artifacts" / os.environ.get("ROBOMASTER_SURVEY_OUTPUT", "lab-camera-survey")
    out.mkdir(parents=True, exist_ok=True)
    os.environ["GZ_PARTITION"] = "lab_survey_" + str(os.getpid())
    rclpy.init()
    node = Check(out)
    geometry = Clearance(root)
    gt = deque(maxlen=100)
    node.create_subscription(
        Odometry, "/ground_truth/odom", lambda m: gt.append(m), qos_profile_sensor_data
    )
    node.create_subscription(
        String,
        "/obstacles/source_status",
        lambda m: node.state.update(sources=json.loads(m.data)),
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    log = (out / "launch.log").open("w")
    process = subprocess.Popen(
        [
            "ros2",
            "launch",
            "robomaster_navigation",
            "demo.launch.py",
            "world:=" + str(root / "ros2_ws/src/robomaster_sim/worlds/robotics_lab.sdf"),
            "navigation:=true",
            "camera_map:=true",
            "tof_mapping:=false",
            "metric:=true",
            "vslam:=true",
            "bootstrap:=false",
            "gui:=false",
            "rviz:=false",
            "vocab:=" + str(root / "ros2_ws/assets/orb_vocab.fbow"),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    node.process = process
    started = time.monotonic()
    deadline = started + float(os.environ.get("ROBOMASTER_SURVEY_SECONDS", "1800"))
    report = dict(completed=False, events=[], samples=[], goals=[], recoveries=0, failed_goals=0)
    gt_origin = None
    origin = None
    last_sample = 0.0
    last_good = None
    history = []

    def pose():
        p = node.odom.pose.pose
        q = p.orientation
        return np.array(
            [
                p.position.x + origin[0],
                p.position.y + origin[1],
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
            ]
        )

    def healthy():
        s = node.state.get("localization", {})
        return (
            s.get("usable", False)
            and s.get("stella", {}).get("state") == "Tracking"
            and time.time() - s.get("updated_unix_s", 0) < 1.5
        )

    def zero():
        from geometry_msgs.msg import Twist

        if rclpy.ok():
            node.pub.publish(Twist())

    def tick():
        nonlocal last_sample
        node.spin()
        if time.monotonic() > deadline:
            raise RuntimeError("Survey time budget reached")
        now = time.monotonic()
        if now - last_sample < 0.5 or origin is None:
            return
        last_sample = now
        s = node.state.get("localization", {})
        f = node.state.get("floor", {})
        p = pose()
        sample = dict(
            wall_s=now - started,
            pose=p.tolist(),
            usable=healthy(),
            stella=s.get("stella"),
            floor_state=f.get("state"),
            floor_reason=f.get("reason"),
            sources=node.state.get("sources"),
            map_revision=s.get("map_revision"),
        )
        if gt:
            g = gt[-1].pose.pose
            q = g.orientation
            sample["gt"] = [
                g.position.x + gt_origin[0],
                g.position.y + gt_origin[1],
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
            ]
            try:
                stamp = gt[-1].header.stamp
                tf = node.tf.lookup_transform(
                    "map", "base_link", Time(seconds=stamp.sec + stamp.nanosec * 1e-9)
                ).transform
                q = tf.rotation
                sample["map_pose"] = [
                    tf.translation.x,
                    tf.translation.y,
                    math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
                ]
            except Exception:
                pass
        report["samples"].append(sample)
        (out / "progress.json").write_text(
            json.dumps(
                dict(
                    wall_s=now - started,
                    current_pose=p.tolist(),
                    healthy=healthy(),
                    floor=f.get("state"),
                    goals=len(report["goals"]),
                    recoveries=report["recoveries"],
                    camera_cells=node.state.get("sources", {}).get("camera_confirmed_cells"),
                )
            )
        )

    def dwell(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            zero()
            tick()

    def move(goal, require_tracking=True, speed=0.06):
        from geometry_msgs.msg import Twist

        goal = np.array(goal)
        start = pose()
        end = time.monotonic() + max(
            35,
            np.linalg.norm(goal[:2] - start[:2]) / speed * 2
            + abs(wrap(goal[2] - start[2])) / 0.055 * 2
            + 15,
        )
        lost_since = None
        while True:
            tick()
            p = pose()
            delta = goal[:2] - p[:2]
            distance = np.linalg.norm(delta)
            angle = wrap(goal[2] - p[2])
            if require_tracking and not healthy():
                zero()
                if lost_since is None:
                    lost_since = time.monotonic()
                grace = (
                    1.2
                    if node.state.get("localization", {}).get("stella", {}).get("state") == "Lost"
                    else 6.0
                )
                if time.monotonic() - lost_since > grace:
                    return False
                continue
            lost_since = None
            if distance < 0.025 and abs(angle) < 0.022:
                return True
            if time.monotonic() > end:
                return False
            # All scripted paths must stay clear of known furniture. This is a
            # simulation test route guard, not a sensor-fed mapping input.
            clearance = geometry.measure(p[0], p[1], p[2])
            if clearance["intersects"]:
                raise RuntimeError("Route envelope intersects " + clearance["nearest"])
            cmd = Twist()
            scale = min(0.65, speed / max(distance, 1e-6)) * max(0, 1 - abs(angle) / 0.3)
            vx, vy = delta * scale
            cmd.linear.x = math.cos(p[2]) * vx + math.sin(p[2]) * vy
            cmd.linear.y = -math.sin(p[2]) * vx + math.cos(p[2]) * vy
            cmd.angular.z = max(-0.055, min(0.055, angle))
            node.pub.publish(cmd)

    def stable(goal, label):
        nonlocal last_good
        ok = move(goal)
        dwell(1.2)
        if ok and healthy():
            last_good = pose().copy()
            history.append(last_good.copy())
            report["goals"].append(dict(label=label, accepted=True, pose=last_good.tolist()))
            return True
        report["failed_goals"] += 1
        report["events"].append(
            dict(
                event="lost_or_rejected",
                label=label,
                pose=pose().tolist(),
                state=node.state.get("localization", {}),
            )
        )
        if last_good is None:
            return False
        report["recoveries"] += 1
        # Backtrack more than the last frame: a pose accepted just before Lost
        # can already be outside the re-localizable view. Never reset SLAM.
        targets = list(reversed(history[:-1]))[:20] if len(history) > 1 else [last_good]
        for checkpoint in targets[:10]:
            if not move(checkpoint, require_tracking=False, speed=0.045):
                continue
            end = time.monotonic() + 2.5
            while time.monotonic() < end and not healthy():
                zero()
                tick()
            if healthy():
                last_good = pose().copy()
                index = next(
                    i
                    for i in range(len(history) - 1, -1, -1)
                    if np.array_equal(history[i], checkpoint)
                )
                del history[index + 1 :]
                break
        report["events"].append(
            dict(event="rollback_result", label=label, recovered=healthy(), pose=pose().tolist())
        )
        return False

    def turn_to(target, label):
        if not healthy():
            return False
        failures = 0
        step = 0
        while abs(wrap(target - pose()[2])) > 0.025:
            current = pose()
            increment = max(-0.0873, min(0.0873, wrap(target - current[2])))
            goal = current.copy()
            goal[2] += increment
            if stable(goal, label):
                # Advance into the new view as well as yawing; keep enough
                # translational baseline to triangulate newly seen surfaces.
                candidate = pose().copy()
                candidate[:2] += 0.07 * np.array([math.cos(target), math.sin(target)])
                candidate[0] = np.clip(candidate[0], -2.5, 2.5)
                candidate[1] = np.clip(candidate[1], -1.115, 1.115)
                if geometry.measure(*candidate)["clearance_m"] > 0.06:
                    stable(candidate, label + "-advance")
                candidate = pose().copy()
                candidate[0] += 0.18 * (-1 if step % 2 == 0 else 1)
                if geometry.measure(*candidate)["clearance_m"] > 0.06:
                    stable(candidate, label + "-baseline")
                step += 1
            else:
                failures += 1
                if not healthy() or failures >= 4:
                    return False
                # A recovered view is approached again from a larger baseline.
                candidate = pose().copy()
                candidate[1] += 0.18 if candidate[1] < 0 else -0.18
                if geometry.measure(*candidate)["clearance_m"] > 0.06:
                    stable(candidate, label + "-alternative")
        return True

    try:
        node.wait(
            lambda: (
                node.odom is not None
                and bool(gt)
                and node.state.get("inertial", {}).get("calibrated")
            ),
            90,
        )
        p = node.odom.pose.pose.position
        origin = (-2.4 - p.x, -1.1 - p.y)
        g = gt[-1].pose.pose.position
        gt_origin = (-2.4 - g.x, -1.1 - g.y)
        report["gt_to_world_offset"] = gt_origin
        dwell(2)
        # Safe local 2-D translation instead of the old empty-room bootstrap.
        for x, y in [
            (-2.1, -1.1),
            (-2.1, -1.3),
            (-2.5, -1.3),
            (-2.5, -0.9),
            (-2.0, -0.9),
            (-2.0, -1.115),
            (-2.4, -1.115),
        ]:
            if healthy():
                break
            move((x, y, 0), require_tracking=False, speed=0.065)
            dwell(1)
        node.wait(healthy, 15)
        last_good = pose().copy()
        history.append(last_good.copy())
        node.dump("initialized")
        for x in [-1.7, -0.9, 0, 0.9, 1.7, 2.5]:
            if not stable((x, -1.115, 0), "south-" + str(x)) and not healthy():
                break
        node.dump("south")
        # At both ends progressively change view and keep translational baseline.
        for label, x, y, target in [
            ("east-north", 2.5, 0.1, math.pi / 2),
            ("east-west", 2.5, 1.115, math.pi),
            ("north-west", -2.4, 1.115, math.pi),
            ("west-south", -2.4, 0.1, -math.pi / 2),
            ("west-east", -2.4, -1.115, 0),
        ]:
            if not healthy():
                break
            # Divide long transfers into short, reversible segments.
            start = pose().copy()
            count = max(1, int(math.ceil(math.hypot(x - start[0], y - start[1]) / 0.35)))
            for step in range(1, count + 1):
                if not stable(
                    (
                        start[0] + (x - start[0]) * step / count,
                        start[1] + (y - start[1]) * step / count,
                        start[2],
                    ),
                    label + "-translate",
                ):
                    if not healthy():
                        break
                    alternative = pose().copy()
                    alternative[0] += 0.1 if alternative[0] < 0 else -0.1
                    stable(alternative, label + "-retry-baseline")
            if not turn_to(target, label + "-turn"):
                report["events"].append(dict(event="heading_not_reached", label=label))
            node.dump(label)
        dwell(3)
        node.dump("final")
        save = node.create_client(Trigger, "/obstacles/save_map")
        if save.wait_for_service(timeout_sec=2):
            future = save.call_async(Trigger.Request())
            node.wait(future.done, 5)
            report["map_export"] = future.result().message
        report["completed"] = True
    except BaseException as error:
        report["error"] = type(error).__name__ + ": " + str(error)
        if node.map is not None:
            node.dump("final")
    finally:
        zero()
        report["wall_s"] = time.monotonic() - started
        report["final_state"] = node.state
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        log.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("samples", "final_state", "events")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

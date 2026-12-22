#!/usr/bin/env python3
"""Isolated physical passage check; ground truth is test-only, no SLAM/Nav2."""

import json
import math
import os
import signal
import subprocess
import time
import xml.etree.ElementTree as E
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from lab_clearance_geometry import Clearance
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import Contacts


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "68":
        raise SystemExit("Requires isolated ROS_DOMAIN_ID=68, Gazebo only")
    root = Path(__file__).resolve().parents[2]
    calibrate = os.environ.get("ROBOMASTER_CLEARANCE_CALIBRATE") == "true"
    output = root / (
        "artifacts/lab-clearance-calibration" if calibrate else "artifacts/lab-clearance"
    )
    output.mkdir(parents=True, exist_ok=True)
    # Gazebo custom attributes are prefix-sensitive: ns0:expressed_in breaks
    # the wheel friction reference frame even when the namespace URI matches.
    E.register_namespace("gz", "http://gazebosim.org/schema")
    geometry = Clearance(root)
    tree = E.parse(root / "ros2_ws/src/robomaster_sim/worlds/robotics_lab.sdf")
    world = tree.find("world")
    robot = E.parse(root / "ros2_ws/src/robomaster_description/models/robomaster/model.sdf").find(
        "model"
    )
    include = world.find("include")
    pose = E.SubElement(robot, "pose")
    pose.text = include.findtext("pose")
    world.remove(include)
    world.append(robot)
    topics = []
    for link in robot.findall("link"):
        collisions = link.findall("collision")
        if not collisions:
            continue
        topic = (
            "/world/robotics_lab/model/robomaster/link/"
            + link.get("name")
            + "/sensor/clearance_contact/contact"
        )
        topics.append(topic)
        sensor = E.SubElement(link, "sensor", name="clearance_contact", type="contact")
        E.SubElement(sensor, "topic").text = topic
        E.SubElement(sensor, "update_rate").text = "10"
        E.SubElement(sensor, "always_on").text = "true"
        contact = E.SubElement(sensor, "contact")
        for collision in collisions:
            E.SubElement(contact, "collision").text = collision.get("name")
    E.SubElement(
        world, "plugin", name="gz::sim::systems::Contact", filename="gz-sim-contact-system"
    )
    scene = output / "contact-world.sdf"
    tree.write(scene, encoding="unicode")
    if scene.read_text().count('gz:expressed_in="base_link"') != 4:
        raise RuntimeError("Test world lost Gazebo wheel friction reference frames")
    os.environ["GZ_PARTITION"] = "lab_clearance_" + str(os.getpid())
    rclpy.init()
    node = Node("lab_clearance")
    latest = {}
    trace = []
    contacts = []
    floor_contacts = 0
    contact_messages = 0

    def contact(msg):
        nonlocal floor_contacts, contact_messages
        contact_messages += 1
        for c in msg.contacts:
            names = [c.collision1.name, c.collision2.name]
            if any("laminate_style_linoleum" in n for n in names):
                floor_contacts += 1
            elif len(contacts) < 100:
                contacts.append(dict(names=names, depths=list(c.depths)))

    node.create_subscription(
        Odometry, "/ground_truth/odom", lambda m: latest.update(odom=m), qos_profile_sensor_data
    )
    for topic in topics:
        node.create_subscription(Contacts, topic, contact, qos_profile_sensor_data)
    command = node.create_publisher(Twist, "/cmd_vel", 10)
    log = (output / "launch.log").open("w")
    processes = []
    report = dict(passed=False, dimensions=geometry.dimensions(), waypoints=[], trace=trace)
    start = time.monotonic()
    try:
        processes.append(
            subprocess.Popen(
                [
                    "ros2",
                    "launch",
                    "robomaster_sim",
                    "sim.launch.py",
                    "world:=" + str(scene),
                    "gui:=false",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        processes.append(
            subprocess.Popen(
                [
                    "ros2",
                    "run",
                    "ros_gz_bridge",
                    "parameter_bridge",
                    *[t + "@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts" for t in topics],
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        deadline = time.monotonic() + 60
        while "odom" not in latest:
            rclpy.spin_once(node, timeout_sec=0.05)
            if time.monotonic() > deadline:
                raise RuntimeError("No ground-truth odometry")
        initial = latest["odom"].pose.pose.position
        offset = (-2.4 - initial.x, -1.1 - initial.y)

        def position():
            p = latest["odom"].pose.pose
            q = p.orientation
            return (
                p.position.x + offset[0],
                p.position.y + offset[1],
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
            )

        waypoints = [
            (-2.4, -1.115, 0),
            (2.55, -1.115, 0),
            (2.55, 1.115, 0),
            (0, 1.115, 0),
            (0, 1.115, math.pi / 2),
            (0, 1.115, 0),
            (-2.4, 1.115, 0),
            (-2.4, -1.1, 0),
        ]
        if calibrate:
            report["calibration"] = []
            for axis, velocity in [
                ("x", 0.04),
                ("x", -0.04),
                ("y", 0.04),
                ("y", -0.04),
                ("yaw", 0.12),
                ("yaw", -0.12),
            ]:
                for settling in (True, False, True):
                    before = position()
                    end = time.monotonic() + (2 if not settling else 1)
                    while time.monotonic() < end:
                        cmd = Twist()
                        if not settling:
                            if axis == "x":
                                cmd.linear.x = velocity
                            elif axis == "y":
                                cmd.linear.y = velocity
                            else:
                                cmd.angular.z = velocity
                        command.publish(cmd)
                        rclpy.spin_once(node, timeout_sec=0.01)
                    if not settling:
                        after = position()
                        report["calibration"].append(
                            dict(axis=axis, command=velocity, before=before, after=after)
                        )
            waypoints = []
        last_record = 0
        for index, (gx, gy, ga) in enumerate(waypoints):
            deadline = time.monotonic() + 150
            while True:
                rclpy.spin_once(node, timeout_sec=0.02)
                x, y, angle = position()
                q = latest["odom"].pose.pose.orientation
                roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
                pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
                if max(abs(roll), abs(pitch)) > 0.35:
                    raise RuntimeError("Robot tilted beyond 20 degrees")
                dx, dy = gx - x, gy - y
                da = math.atan2(math.sin(ga - angle), math.cos(ga - angle))
                distance = math.hypot(dx, dy)
                if distance < 0.025 and abs(da) < 0.025:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("Passage timeout at " + str(index))
                cmd = Twist()
                scale = min(1.0, 0.08 / max(distance, 1e-6)) * max(0.0, 1.0 - abs(da) / 0.25)
                wx, wy = dx * scale, dy * scale
                cmd.linear.x = math.cos(angle) * wx + math.sin(angle) * wy
                cmd.linear.y = -math.sin(angle) * wx + math.cos(angle) * wy
                cmd.angular.z = max(-0.4, min(0.4, 2 * da))
                command.publish(cmd)
                if time.monotonic() - last_record > 0.2:
                    last_record = time.monotonic()
                    trace.append(
                        dict(
                            wall_s=last_record - start,
                            x=x,
                            y=y,
                            yaw=angle,
                            roll=roll,
                            pitch=pitch,
                            z=latest["odom"].pose.pose.position.z,
                            **geometry.measure(x, y, angle),
                        )
                    )
                    (output / "live.json").write_text(
                        json.dumps(
                            dict(
                                waypoint=index,
                                position=[x, y, angle],
                                contacts=len(contacts),
                                floor_contacts=floor_contacts,
                            )
                        )
                    )
            command.publish(Twist())
            report["waypoints"].append(
                dict(index=index, goal=[gx, gy, ga], actual=list(position()))
            )
        report["passed"] = not calibrate and (
            not contacts and floor_contacts > 0 and all(not t["intersects"] for t in trace)
        )
    except BaseException as error:
        report["error"] = type(error).__name__ + ": " + str(error)
        raise
    finally:
        command.publish(Twist())
        report.update(
            wall_s=time.monotonic() - start,
            contacts=contacts,
            floor_contacts=floor_contacts,
            contact_messages=contact_messages,
        )
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
        for process in processes:
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        node.destroy_node()
        rclpy.shutdown()
        log.close()
    print(json.dumps({k: v for k, v in report.items() if k != "trace"}, indent=2))


if __name__ == "__main__":
    main()

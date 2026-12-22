#!/usr/bin/env python3
"""Capture fixed Gazebo cameras without starting SLAM or moving the robot."""

import os
import signal
import subprocess
import time
import xml.etree.ElementTree as E
from pathlib import Path

import rclpy
from PIL import Image
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image as ImageMsg


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "67":
        raise SystemExit("Use isolated ROS_DOMAIN_ID=67")
    root = Path(__file__).resolve().parents[2]
    output = root / "artifacts/robotics-lab-preview"
    output.mkdir(parents=True, exist_ok=True)
    # Keep Gazebo extension spelling when embedding the robot model.
    E.register_namespace("gz", "http://gazebosim.org/schema")
    tree = E.parse(root / "ros2_ws/src/robomaster_sim/worlds/robotics_lab.sdf")
    world = tree.getroot().find("world")
    # Only fixed preview cameras run; the production world keeps all robot sensors.
    include = world.find("include")
    robot = (
        E.parse(root / "ros2_ws/src/robomaster_description/models/robomaster/model.sdf")
        .getroot()
        .find("model")
    )
    pose = robot.find("pose")
    if pose is None:
        pose = E.SubElement(robot, "pose")
    pose.text = include.findtext("pose")
    static = robot.find("static")
    if static is None:
        static = E.SubElement(robot, "static")
    static.text = "true"
    for link in robot.findall("link"):
        for sensor in link.findall("sensor"):
            link.remove(sensor)
    for plugin in robot.findall("plugin"):
        robot.remove(plugin)
    world.remove(include)
    world.append(robot)
    views = dict(
        overhead="0 0 8 0 1.57079632679 1.57079632679",
        entrance="-3.75 -1.7 2.5 0 .40 .33",
        opposite="3.7 1.65 2.5 0 .43 -2.82",
        wall_details="-1.75 .65 1.45 0 0 1.57079632679",
        outlet_detail="-1.8 1.84 .48 0 0 1.57079632679",
    )
    for name, pose in views.items():
        model = E.SubElement(world, "model", name="preview_" + name)
        E.SubElement(model, "static").text = "true"
        E.SubElement(model, "pose").text = pose
        link = E.SubElement(model, "link", name="camera")
        sensor = E.SubElement(link, "sensor", name=name, type="camera")
        E.SubElement(sensor, "topic").text = "/room_preview/" + name
        E.SubElement(sensor, "update_rate").text = "1"
        E.SubElement(sensor, "always_on").text = "true"
        cam = E.SubElement(sensor, "camera")
        E.SubElement(cam, "horizontal_fov").text = "1.25"
        im = E.SubElement(cam, "image")
        E.SubElement(im, "width").text = "1600"
        E.SubElement(im, "height").text = "1000"
        E.SubElement(im, "format").text = "R8G8B8"
        clip = E.SubElement(cam, "clip")
        E.SubElement(clip, "near").text = ".05"
        E.SubElement(clip, "far").text = "30"
    scene = output / "preview.sdf"
    tree.write(scene, encoding="unicode")
    os.environ["GZ_PARTITION"] = "lab_preview_" + str(os.getpid())
    os.environ["GZ_SIM_RESOURCE_PATH"] = (
        str(root / "ros2_ws/src/robomaster_description/models")
        + ":"
        + os.environ.get("GZ_SIM_RESOURCE_PATH", "")
    )
    rclpy.init()
    node = Node("lab_preview")
    received = {}
    counts = {name: 0 for name in views}

    def receive(msg, name):
        counts[name] += 1
        if counts[name] < 3:
            return
        if msg.encoding not in ("rgb8", "bgr8"):
            raise RuntimeError(msg.encoding)
        image = Image.frombytes(
            "RGB",
            (msg.width, msg.height),
            bytes(msg.data),
            "raw",
            "RGB" if msg.encoding == "rgb8" else "BGR",
            msg.step,
        )
        image.save(output / (name + ".png"))
        received[name] = True

    for name in views:
        node.create_subscription(
            ImageMsg,
            "/room_preview/" + name,
            lambda m, n=name: receive(m, n),
            qos_profile_sensor_data,
        )
    log = (output / "launch.log").open("w")
    processes = []
    try:
        processes.append(
            subprocess.Popen(
                ["gz", "sim", "-r", "-s", "--render-engine", "ogre", str(scene)],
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
                    *[
                        "/room_preview/" + name + "@sensor_msgs/msg/Image[gz.msgs.Image"
                        for name in views
                    ],
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        deadline = time.monotonic() + 100
        while len(received) < len(views):
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() > deadline:
                raise RuntimeError("Preview timeout: " + str(received))
        print("Saved Gazebo views:", ", ".join(received))
    finally:
        for p in processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        log.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

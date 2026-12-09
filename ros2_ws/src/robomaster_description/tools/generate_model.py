#!/usr/bin/env python3
"""Generate URDF and native SDF from shared geometry (metres/radians).

Approximate EP/S1 silhouette, not manufacturer CAD. Mecanum sphere contacts and
anisotropic friction follow the gz-sim8 mecanum example (Apache-2.0).
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINKS = [
    ("base_link", None, (0, 0, 0), (0, 0, 0), "fixed", (0, 0, 1), 2.5),
    ("gimbal_yaw_link", "base_link", (0, 0, 0.08), (0, 0, 0), "revolute", (0, 0, 1), 0.35),
    (
        "gimbal_pitch_link",
        "gimbal_yaw_link",
        (0.015, 0, 0.065),
        (0, 0, 0),
        "revolute",
        (0, 1, 0),
        0.25,
    ),
    ("camera_link", "gimbal_pitch_link", (0.07, 0, 0.065), (0, 0, 0), "fixed", (0, 0, 1), 0.025),
    (
        "camera_optical_frame",
        "camera_link",
        (0, 0, 0),
        (-math.pi / 2, 0, -math.pi / 2),
        "fixed",
        (0, 0, 1),
        0.001,
    ),
    ("tof_link", "camera_link", (0, 0, 0.035), (0, 0, 0), "fixed", (0, 0, 1), 0.025),
]
for name, x, y in [
    ("front_left", 0.115, 0.135),
    ("front_right", 0.115, -0.135),
    ("rear_left", -0.115, 0.135),
    ("rear_right", -0.115, -0.135),
]:
    LINKS.append(
        (
            name + "_wheel",
            "base_link",
            (x, y, -0.035),
            (-math.pi / 2, 0, 0),
            "continuous",
            (0, 0, 1),
            0.12,
        )
    )


def sub(parent, tag, text=None, **attrs):
    e = ET.SubElement(parent, tag, attrs)
    if text is not None:
        e.text = str(text)
    return e


def vector(v):
    return " ".join(f"{x:.8g}" for x in v)


def geometry(name):
    if name == "base_link":
        return "box", (0.29, 0.20, 0.085), (0.0, 0.0, 0.0), (0.12, 0.14, 0.18, 1)
    if name == "gimbal_yaw_link":
        return "box", (0.12, 0.13, 0.07), (0, 0, 0.025), (0.72, 0.75, 0.78, 1)
    if name == "gimbal_pitch_link":
        return "box", (0.13, 0.085, 0.07), (0.025, 0, 0.0), (0.18, 0.22, 0.28, 1)
    if name == "camera_link":
        return "box", (0.025, 0.04, 0.025), (-0.013, 0, 0), (0.03, 0.03, 0.03, 1)
    if name.endswith("_wheel"):
        return "cylinder", (0.075, 0.04), (0, 0, 0), (0.08, 0.08, 0.08, 1)
    return None


def urdf():
    robot = ET.Element("robot", name="robomaster")
    for name, parent, pos, rpy, kind, axis, mass in LINKS:
        link = sub(robot, "link", name=name)
        inertial = sub(link, "inertial")
        sub(inertial, "mass", value=str(mass))
        sub(
            inertial,
            "inertia",
            ixx=str(mass * 0.003),
            iyy=str(mass * 0.003),
            izz=str(mass * 0.003),
            ixy="0",
            ixz="0",
            iyz="0",
        )
        shape = geometry(name)
        if shape:
            typ, size, offset, color = shape
            for label in ["visual", "collision"]:
                item = sub(link, label)
                sub(item, "origin", xyz=vector(offset), rpy="0 0 0")
                geom = sub(item, "geometry")
                if typ == "box":
                    sub(geom, "box", size=vector(size))
                else:
                    sub(geom, "cylinder", radius=str(size[0]), length=str(size[1]))
                if label == "visual":
                    sub(sub(item, "material", name=name + "_color"), "color", rgba=vector(color))
        if name == "gimbal_pitch_link":
            visual = sub(link, "visual")
            sub(visual, "origin", xyz=".12 0 0", rpy="0 1.5707963 0")
            sub(sub(visual, "geometry"), "cylinder", radius=".017", length=".14")
            sub(sub(visual, "material", name="barrel_color"), "color", rgba=".08 .09 .1 1")
        if parent:
            joint = sub(robot, "joint", name=name + "_joint", type=kind)
            sub(joint, "parent", link=parent)
            sub(joint, "child", link=name)
            sub(joint, "origin", xyz=vector(pos), rpy=vector(rpy))
            if kind != "fixed":
                sub(joint, "axis", xyz=vector(axis))
                sub(
                    joint,
                    "limit",
                    lower=str(-4.36 if "yaw" in name else -0.35),
                    upper=str(4.36 if "yaw" in name else 0.61),
                    effort="8",
                    velocity="15",
                )
    return robot


def sdf():
    root = ET.Element("sdf", version="1.9", attrib={"xmlns:gz": "http://gazebosim.org/schema"})
    model = sub(root, "model", name="robomaster")
    sub(model, "self_collide", "false")
    for name, parent, pos, rpy, kind, axis, mass in LINKS:
        link = sub(model, "link", name=name)
        if parent:
            sub(link, "pose", vector(pos + rpy), relative_to=parent)
        inertial = sub(link, "inertial")
        sub(inertial, "mass", mass)
        inertia = sub(inertial, "inertia")
        for tag in ["ixx", "iyy", "izz"]:
            sub(inertia, tag, mass * 0.003)
        shape = geometry(name)
        if shape:
            typ, size, offset, color = shape
            for label in ["visual", "collision"]:
                item = sub(link, label, name=label)
                sub(item, "pose", vector(offset + (0, 0, 0)))
                geom = sub(item, "geometry")
                if typ == "box":
                    sub(sub(geom, "box"), "size", vector(size))
                elif label == "collision":
                    sub(sub(geom, "sphere"), "radius", size[0])
                    ode = sub(sub(sub(item, "surface"), "friction"), "ode")
                    sub(ode, "mu", 1)
                    sub(ode, "mu2", 0)
                    direction = (
                        "1 -1 0" if name.startswith(("front_left", "rear_right")) else "1 1 0"
                    )
                    sub(ode, "fdir1", direction, **{"gz:expressed_in": "base_link"})
                else:
                    cyl = sub(geom, "cylinder")
                    sub(cyl, "radius", size[0])
                    sub(cyl, "length", size[1])
                if label == "visual":
                    mat = sub(item, "material")
                    sub(mat, "ambient", vector(color))
                    sub(mat, "diffuse", vector(color))
            if name.endswith("_wheel"):
                # Decorative roller tread: contact physics is the anisotropic sphere above.
                for i in range(10):
                    a = i * 2 * math.pi / 10
                    roller = sub(link, "visual", name=f"roller_{i}")
                    sub(
                        roller,
                        "pose",
                        vector((0.067 * math.cos(a), 0.067 * math.sin(a), 0, 0.7, 0, a)),
                    )
                    cyl = sub(sub(roller, "geometry"), "cylinder")
                    sub(cyl, "radius", 0.012)
                    sub(cyl, "length", 0.047)
                    mat = sub(roller, "material")
                    sub(mat, "diffuse", ".3 .32 .35 1")
            if name == "gimbal_pitch_link":
                barrel = sub(link, "visual", name="barrel")
                sub(barrel, "pose", ".12 0 0 0 1.5707963 0")
                cyl = sub(sub(barrel, "geometry"), "cylinder")
                sub(cyl, "radius", 0.017)
                sub(cyl, "length", 0.14)
                sub(sub(barrel, "material"), "diffuse", ".08 .09 .1 1")
        if name == "base_link":
            sensor = sub(link, "sensor", name="imu", type="imu")
            sub(sensor, "topic", "/imu/data")
            sub(sensor, "update_rate", 100)
            sub(sensor, "always_on", "true")
            sub(sensor, "gz_frame_id", "base_link")
            sub(sensor, "imu")
        if name == "camera_link":
            sensor = sub(link, "sensor", name="camera", type="camera")
            sub(sensor, "topic", "/camera/image_raw")
            sub(sensor, "gz_frame_id", "camera_optical_frame")
            sub(sensor, "update_rate", 15)
            sub(sensor, "always_on", "true")
            cam = sub(sensor, "camera")
            sub(cam, "horizontal_fov", 1.2)
            image = sub(cam, "image")
            sub(image, "width", 640)
            sub(image, "height", 480)
            sub(image, "format", "R8G8B8")
            clip = sub(cam, "clip")
            sub(clip, "near", 0.005)
            sub(clip, "far", 15)
            sub(cam, "camera_info_topic", "/camera/camera_info")
        if name == "tof_link":
            sensor = sub(link, "sensor", name="tof_rays", type="gpu_lidar")
            sub(sensor, "topic", "/tof/rays")
            sub(sensor, "gz_frame_id", "tof_link")
            sub(sensor, "update_rate", 20)
            lidar = sub(sensor, "lidar")
            scan = sub(lidar, "scan")
            hor = sub(scan, "horizontal")
            for tag, val in [
                ("samples", 11),
                ("resolution", 1),
                ("min_angle", -math.radians(10)),
                ("max_angle", math.radians(10)),
            ]:
                sub(hor, tag, val)
            ver = sub(scan, "vertical")
            for tag, val in [
                ("samples", 11),
                ("resolution", 1),
                ("min_angle", -math.radians(10)),
                ("max_angle", math.radians(10)),
            ]:
                sub(ver, tag, val)
            ran = sub(lidar, "range")
            for tag, val in [("min", 0.05), ("max", 8), ("resolution", 0.01)]:
                sub(ran, tag, val)
        if parent:
            joint = sub(
                model,
                "joint",
                name=name + "_joint",
                type="revolute" if kind == "continuous" else kind,
            )
            sub(joint, "parent", parent)
            sub(joint, "child", name)
            if kind != "fixed":
                ax = sub(joint, "axis")
                sub(ax, "xyz", vector(axis))
                lim = sub(ax, "limit")
                low, high = (
                    (-1e16, 1e16)
                    if kind == "continuous"
                    else ((-4.36, 4.36) if "yaw" in name else (-0.35, 0.61))
                )
                for tag, val in [("lower", low), ("upper", high), ("effort", 8), ("velocity", 30)]:
                    sub(lim, tag, val)
                sub(sub(ax, "dynamics"), "damping", 0.02)
    drive = sub(
        model,
        "plugin",
        filename="gz-sim-mecanum-drive-system",
        name="gz::sim::systems::MecanumDrive",
    )
    for tag, name in [
        ("front_left_joint", "front_left"),
        ("front_right_joint", "front_right"),
        ("back_left_joint", "rear_left"),
        ("back_right_joint", "rear_right"),
    ]:
        sub(drive, tag, name + "_wheel_joint")
    for tag, val in [
        ("wheel_separation", 0.27),
        ("wheelbase", 0.23),
        ("wheel_radius", 0.075),
        ("topic", "/model/robomaster/cmd_vel"),
        ("odom_topic", "/model/robomaster/odometry"),
        ("tf_topic", "/model/robomaster/tf"),
        ("frame_id", "odom"),
        ("child_frame_id", "base_link"),
        ("odom_publish_frequency", 30),
        ("min_acceleration", -1),
        ("max_acceleration", 1),
    ]:
        sub(drive, tag, val)
    for joint in ["gimbal_yaw_link", "gimbal_pitch_link"]:
        controller = sub(
            model,
            "plugin",
            filename="gz-sim-joint-position-controller-system",
            name="gz::sim::systems::JointPositionController",
        )
        for tag, val in [
            ("joint_name", joint + "_joint"),
            ("topic", "/gimbal/" + ("yaw" if "yaw" in joint else "pitch") + "/target"),
            ("p_gain", 12),
            ("i_gain", 0),
            ("d_gain", 0.5),
            ("cmd_max", 3),
            ("cmd_min", -3),
        ]:
            sub(controller, tag, val)
    js = sub(
        model,
        "plugin",
        filename="gz-sim-joint-state-publisher-system",
        name="gz::sim::systems::JointStatePublisher",
    )
    sub(js, "topic", "/joint_states")
    gt = sub(
        model,
        "plugin",
        filename="gz-sim-odometry-publisher-system",
        name="gz::sim::systems::OdometryPublisher",
    )
    for tag, val in [
        ("odom_topic", "/ground_truth/odom"),
        ("tf_topic", "/ground_truth/tf"),
        ("odom_frame", "world"),
        ("robot_base_frame", "base_link"),
        ("dimensions", 3),
        ("odom_publish_frequency", 30),
    ]:
        sub(gt, tag, val)
    return root


def write(path, root):
    ET.indent(root)
    path.write_text(ET.tostring(root, encoding="unicode") + "\n")


if __name__ == "__main__":
    write(ROOT / "urdf/robomaster.urdf", urdf())
    write(ROOT / "models/robomaster/model.sdf", sdf())

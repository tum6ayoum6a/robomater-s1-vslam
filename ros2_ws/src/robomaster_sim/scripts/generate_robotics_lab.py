#!/usr/bin/env python3
"""Generate a self-contained 8 x 4 m robotics classroom from primitive geometry."""

import math
import random
import xml.etree.ElementTree as E
from pathlib import Path

COLORS = dict(
    wall=(0.88, 0.89, 0.86),
    wood=(0.64, 0.49, 0.32),
    metal=(0.24, 0.28, 0.3),
    blue=(0.08, 0.19, 0.28),
    black=(0.035, 0.045, 0.055),
    red=(0.55, 0.10, 0.08),
    cardboard=(0.56, 0.36, 0.18),
    white=(0.91, 0.92, 0.9),
    orange=(0.9, 0.35, 0.04),
)


def build(path):
    sdf = E.Element("sdf", version="1.9")
    world = E.SubElement(sdf, "world", name="robotics_lab")
    physics = E.SubElement(world, "physics", name="default", type="ignored")
    E.SubElement(physics, "max_step_size").text = "0.002"
    E.SubElement(physics, "real_time_factor").text = "1"
    for name, filename in [
        ("Physics", "physics"),
        ("UserCommands", "user-commands"),
        ("SceneBroadcaster", "scene-broadcaster"),
        ("Imu", "imu"),
        ("Sensors", "sensors"),
    ]:
        p = E.SubElement(
            world,
            "plugin",
            name="gz::sim::systems::" + name,
            filename="gz-sim-" + filename + "-system",
        )
        if name == "Sensors":
            E.SubElement(p, "render_engine").text = "ogre"
    scene = E.SubElement(world, "scene")
    E.SubElement(scene, "ambient").text = ".65 .65 .65 1"
    E.SubElement(scene, "background").text = ".64 .69 .74 1"
    light = E.SubElement(world, "light", name="ceiling_light", type="directional")
    E.SubElement(light, "pose").text = "0 0 5 0 0 0"
    E.SubElement(light, "diffuse").text = ".85 .85 .82 1"
    E.SubElement(light, "direction").text = "-.25 -.3 -1"
    E.SubElement(light, "cast_shadows").text = "true"

    def model(name, x=0, y=0, z=0, yaw=0):
        m = E.SubElement(world, "model", name=name)
        E.SubElement(m, "static").text = "true"
        E.SubElement(m, "pose").text = f"{x} {y} {z} 0 0 {yaw}"
        return E.SubElement(m, "link", name="body")

    serial = 0

    def shape(link, pos, size, color="wood", collision=True, rot=(0, 0, 0), cylinder=False):
        nonlocal serial
        serial += 1
        for kind in ["visual", "collision"] if collision else ["visual"]:
            el = E.SubElement(link, kind, name=f"part_{serial}_{kind}")
            E.SubElement(el, "pose").text = " ".join(map(str, (*pos, *rot)))
            g = E.SubElement(el, "geometry")
            if cylinder:
                c = E.SubElement(g, "cylinder")
                E.SubElement(c, "radius").text = str(size[0])
                E.SubElement(c, "length").text = str(size[1])
            else:
                E.SubElement(E.SubElement(g, "box"), "size").text = " ".join(map(str, size))
            if kind == "visual":
                mat = E.SubElement(el, "material")
                rgb = COLORS[color] if isinstance(color, str) else color
                for key in ("ambient", "diffuse"):
                    E.SubElement(mat, key).text = " ".join(map(str, (*rgb, 1)))
        return serial

    floor = model("laminate_style_linoleum")
    shape(floor, (0, 0, -0.045), (8.16, 4.16, 0.09), (0.39, 0.3, 0.22))
    rng = random.Random(20261222)
    for row in range(20):
        y = -1.9 + row * 0.2
        for col in range(8):
            x = -3.5 + col
            tone = rng.uniform(-0.035, 0.035)
            color = (0.64 + tone, 0.53 + tone, 0.39 + tone)
            shape(floor, (x, y, 0.001), (0.997, 0.197, 0.002), color, False)
            for grain in range(3):
                shape(
                    floor,
                    (x + rng.uniform(-0.25, 0.25), y + rng.uniform(-0.08, 0.08), 0.0022),
                    (rng.uniform(0.18, 0.55), 0.002, 0.0003),
                    (0.53 + tone, 0.43 + tone, 0.31 + tone),
                    False,
                )
    walls = model("walls")
    for pos, size in [
        ((0, 2.05, 1.4), (8.2, 0.1, 2.8)),
        ((-4.05, 0, 1.4), (0.1, 4, 2.8)),
        ((4.05, 0, 1.4), (0.1, 4, 2.8)),
        ((-3.425, -2.05, 1.4), (1.25, 0.1, 2.8)),
        ((1.325, -2.05, 1.4), (5.45, 0.1, 2.8)),
        ((-2.1, -2.05, 2.5), (1.4, 0.1, 0.6)),
    ]:
        shape(walls, pos, size, "wall")
    for pos, size in [
        ((0, 1.989, 0.06), (8, 0.022, 0.12)),
        ((-3.989, 0, 0.06), (0.022, 4, 0.12)),
        ((3.989, 0, 0.06), (0.022, 4, 0.12)),
    ]:
        shape(walls, pos, size, (0.47, 0.49, 0.46))
    door = model("white_double_door", -2.1, -2.02)
    for x in [-0.35, 0.35]:
        shape(door, (x, 0, 1.08), (0.688, 0.06, 2.16), "white")
        for z in [0.6, 1.55]:
            shape(door, (x, 0.034, z), (0.52, 0.012, 0.7), (0.82, 0.83, 0.82), False)
        shape(door, (x * 0.2, 0.065, 1.05), (0.035, 0.06, 0.13), "metal")
    for x in [-0.74, 0.74]:
        shape(door, (x, 0, 1.12), (0.07, 0.13, 2.24), "white")

    def table(name, x, y, length=1.2, w=0.6, yaw=0):
        t = model(name, x, y, yaw=yaw)
        shape(t, (0, 0, 0.745), (length, w, 0.045), (0.72, 0.6, 0.43))
        for xx in [-length / 2 + 0.07, length / 2 - 0.07]:
            for yy in [-w / 2 + 0.06, w / 2 - 0.06]:
                shape(t, (xx, yy, 0.35), (0.045, 0.045, 0.7), "metal")
        shape(t, (0, w / 2 - 0.06, 0.58), (length - 0.1, 0.035, 0.04), "metal")
        return t

    def chair(name, x, y, yaw=0, tucked=False):
        c = model(name, x, y, yaw=yaw)
        shape(c, (0, 0, 0.43), (0.4, 0.38, 0.055), "blue")
        height = 0.65 if tucked else 0.84
        shape(c, (0, 0.17, (height + 0.46) / 2), (0.4, 0.045, height - 0.46), "blue")
        for xx in [-0.15, 0.15]:
            for yy in [-0.13, 0.13]:
                shape(c, (xx, yy, 0.21), (0.025, 0.025, 0.42), "metal")
        return c

    table("central_empty_table", 0, 0, 2.4, 1.2)
    for i, x in enumerate([-0.85, 0, 0.85]):
        chair("central_north_chair_" + str(i), x, 0.65)
        chair("central_south_chair_" + str(i), x, -0.65, math.pi)
    chair("central_west_chair", -1.42, 0, -math.pi / 2)
    chair("central_east_chair", 1.42, 0, math.pi / 2)

    def laptop(link, x=0, y=0):
        shape(link, (x, y, 0.785), (0.32, 0.23, 0.025), "metal")
        shape(link, (x, y + 0.105, 0.905), (0.32, 0.025, 0.23), "black")
        shape(link, (x, y + 0.089, 0.905), (0.28, 0.004, 0.18), (0.1, 0.31, 0.42), False)
        shape(link, (x, y - 0.02, 0.801), (0.27, 0.12, 0.004), "black", False)

    def arm(link, x=0, y=0):
        shape(link, (x, y, 0.80), (0.18, 0.18, 0.08), "metal")
        shape(link, (x, y, 0.88), (0.055, 0.12), "orange", cylinder=True)
        shape(link, (x + 0.065, y, 1.04), (0.08, 0.08, 0.29), "orange", rot=(0, 0.45, 0))
        shape(link, (x + 0.19, y, 1.18), (0.26, 0.07, 0.07), "orange", rot=(0, -0.2, 0))
        shape(link, (x + 0.33, y, 1.21), (0.045, 0.1, 0.07), "metal")
        for yy in [-0.05, 0.05]:
            shape(link, (x + 0.37, y + yy, 1.19), (0.09, 0.018, 0.02), "black")

    def platform(link, x=0, y=0):
        shape(link, (x, y, 0.83), (0.3, 0.23, 0.09), (0.8, 0.66, 0.08))
        for xx in [-0.1, 0.1]:
            for yy in [-0.14, 0.14]:
                shape(
                    link,
                    (x + xx, y + yy, 0.80),
                    (0.045, 0.035),
                    "black",
                    rot=(math.pi / 2, 0, 0),
                    cylinder=True,
                )
        shape(link, (x, y, 0.92), (0.07, 0.07, 0.09), "metal")

    for i, x in enumerate([-1.8, -0.6, 0.6, 1.8, 2.9]):
        t = table("north_workbench_" + str(i), x, 1.7, length=1.0 if i == 4 else 1.2)
        chair("north_tucked_chair_" + str(i), x, 1.63, math.pi, True)
        if i % 3 == 0:
            laptop(t, -0.2, 0)
            platform(t, 0.3, 0)
        elif i % 3 == 1:
            arm(t, -0.15, 0)
        else:
            laptop(t, 0.2, 0)
            shape(t, (-0.3, 0, 0.81), (0.24, 0.2, 0.09), "white")
    for i, y in enumerate([1.1, -0.1, -1.3]):
        t = table("east_workbench_" + str(i), 3.7, y, yaw=-math.pi / 2)
        chair("east_tucked_chair_" + str(i), 3.63, y, math.pi / 2, True)
        if i % 2:
            arm(t, -0.1, 0)
        else:
            laptop(t, -0.25, 0)
            platform(t, 0.3, 0)
    for i, x in enumerate([-0.1, 1.1]):
        t = table("south_workbench_" + str(i), x, -1.7, yaw=math.pi)
        chair("south_tucked_chair_" + str(i), x, -1.63, 0, True)
        laptop(t, -0.25, 0)
        platform(t, 0.3, 0)

    def shelf(name, x, y, yaw=0):
        s = model(name, x, y, yaw=yaw)
        for xx in [-0.56, 0.56]:
            for yy in [-0.24, 0.24]:
                shape(s, (xx, yy, 0.95), (0.035, 0.035, 1.9), "red")
        for z in [0.12, 0.62, 1.12, 1.62]:
            shape(s, (0, 0, z), (1.16, 0.52, 0.035), "metal")
            for i, xx in enumerate([-0.36, 0, 0.36]):
                h = 0.25 + 0.05 * ((int(z * 10) + i) % 3)
                shape(
                    s,
                    (xx, 0.01, z + 0.02 + h / 2),
                    (0.3, 0.42, h),
                    (0.5 + i * 0.045, 0.34 + i * 0.025, 0.18 + i * 0.015),
                )
                shape(s, (xx, -0.205, z + 0.09), (0.12, 0.003, 0.07), "white", False)

    shelf("west_box_shelving", -3.7, 1.25, math.pi / 2)
    shelf("south_box_shelving", 2.35, -1.7)
    board = model("interactive_board_on_stand", -3.25, -0.95, yaw=math.pi / 2 + 0.25)
    shape(board, (0, 0, 1.45), (1.2, 0.09, 0.73), "black")
    shape(board, (0, -0.051, 1.45), (1.1, 0.009, 0.63), (0.16, 0.27, 0.35), False)
    for xx in [-0.43, 0.43]:
        shape(board, (xx, 0, 0.65), (0.04, 0.045, 1.3), "metal")
        shape(board, (xx, 0, 0.055), (0.07, 0.6, 0.05), "metal")
        for yy in [-0.24, 0.24]:
            shape(
                board,
                (xx, yy, 0.04),
                (0.035, 0.03),
                "black",
                rot=(math.pi / 2, 0, 0),
                cylinder=True,
            )

    def wall_art(name, x, y, yaw, style):
        panel = model(name, x, y, yaw=yaw)
        shape(panel, (0, 0, 1.65), (0.55, 0.006, 0.68), (0.9, 0.89, 0.84), False)
        shape(panel, (0, -0.005, 1.92), (0.43, 0.003, 0.035), (0.1, 0.26, 0.35), False)
        if style % 2 == 0:
            # Printed robot-arm schematic with joints and connecting strokes.
            for xx, zz, angle in [(-0.12, 1.46, -0.8), (-0.02, 1.62, 0.4), (0.12, 1.69, -0.25)]:
                shape(
                    panel,
                    (xx, -0.006, zz),
                    (0.21, 0.003, 0.014),
                    (0.14, 0.19, 0.23),
                    False,
                    rot=(0, angle, 0),
                )
            for xx, zz in [(-0.18, 1.39), (-0.07, 1.56), (0.08, 1.67), (0.2, 1.72)]:
                shape(panel, (xx, -0.009, zz), (0.032, 0.003, 0.032), (0.7, 0.27, 0.08), False)
        else:
            for xx, zz in [(-0.13, 1.5), (0.13, 1.5), (-0.13, 1.72), (0.13, 1.72)]:
                shape(panel, (xx, -0.006, zz), (0.09, 0.003, 0.065), (0.12, 0.25, 0.31), False)
            shape(panel, (0, -0.006, 1.61), (0.3, 0.003, 0.014), (0.16, 0.18, 0.19), False)
            shape(panel, (0, -0.006, 1.61), (0.014, 0.003, 0.26), (0.16, 0.18, 0.19), False)
        for i in range(4):
            shape(
                panel,
                (-0.025, -0.007, 1.38 + i * 0.025),
                (0.38 - i * 0.025, 0.003, 0.006),
                (0.28, 0.3, 0.3),
                False,
            )

    for i, x in enumerate([-1.75, 0.35, 2.65]):
        wall_art("north_robotics_poster_" + str(i), x, 1.982, 0, i)
    for i, x in enumerate([-0.35, 1.05]):
        wall_art("south_robotics_poster_" + str(i), x, -1.982, math.pi, i + 1)
    wall_art("east_robotics_poster", 3.982, 0.15, -math.pi / 2, 0)
    wall_art("west_robotics_poster", -3.982, 0.1, math.pi / 2, 1)

    def outlet(name, x, y, yaw):
        panel = model(name, x, y, yaw=yaw)
        shape(panel, (0, 0, 0.48), (0.14, 0.012, 0.08), "white", False)
        for xx in [-0.035, 0.035]:
            shape(panel, (xx, -0.008, 0.48), (0.052, 0.003, 0.052), (0.73, 0.74, 0.72), False)
            for dx in [-0.009, 0.009]:
                shape(panel, (xx + dx, -0.011, 0.48), (0.006, 0.002, 0.009), "black", False)

    for i, x in enumerate([-1.8, -0.6, 0.6, 1.8, 2.9]):
        outlet("north_outlet_" + str(i), x, 1.979, 0)
    for i, x in enumerate([-0.1, 1.1]):
        outlet("south_outlet_" + str(i), x, -1.979, math.pi)
    for i, y in enumerate([1.1, -0.1, -1.3]):
        outlet("east_outlet_" + str(i), 3.979, y, -math.pi / 2)

    robot = E.SubElement(world, "include")
    E.SubElement(robot, "uri").text = "model://robomaster"
    E.SubElement(robot, "pose").text = "-2.4 -1.1 .115 0 0 0"
    E.indent(sdf)
    path.parent.mkdir(parents=True, exist_ok=True)
    E.ElementTree(sdf).write(path, encoding="unicode", xml_declaration=True)


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1] / "worlds/robotics_lab.sdf")

"""Conservative planar clearance from the classroom SDF, at robot height."""

import xml.etree.ElementTree as E
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation
from shapely import affinity
from shapely.geometry import MultiPoint, box
from shapely.ops import unary_union


def transform(pose):
    values = list(
        map(float, (pose.text if pose is not None and pose.text else "0 0 0 0 0 0").split())
    )
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", values[3:]).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


def vertices(element, matrix):
    geometry = element.find("geometry")
    if geometry.find("box") is not None:
        size = np.array(list(map(float, geometry.findtext("box/size").split()))) / 2
        points = np.array(list(product(*[[-s, s] for s in size])))
    elif geometry.find("sphere") is not None:
        radius = float(geometry.findtext("sphere/radius"))
        # A circumscribed cube is conservative for bounding extents.
        points = np.array(list(product([-radius, radius], repeat=3)))
    elif geometry.find("cylinder") is not None:
        radius = float(geometry.findtext("cylinder/radius"))
        half = float(geometry.findtext("cylinder/length")) / 2
        points = np.array(
            [(x, y, z) for x, y, z in product([-radius, radius], [-radius, radius], [-half, half])]
        )
    else:
        raise ValueError("Unsupported geometry")
    return points @ matrix[:3, :3].T + matrix[:3, 3]


class Clearance:
    def __init__(self, root):
        robot = E.parse(
            root / "ros2_ws/src/robomaster_description/models/robomaster/model.sdf"
        ).find("model")
        links = {link.get("name"): link for link in robot.findall("link")}
        resolved = {}

        def frame(name):
            if name in resolved:
                return resolved[name]
            link = links[name]
            pose = link.find("pose")
            relative = pose.get("relative_to") if pose is not None else None
            resolved[name] = (frame(relative) if relative else np.eye(4)) @ transform(pose)
            return resolved[name]

        points = []
        for name, link in links.items():
            for element in link.findall("collision") + link.findall("visual[@name='barrel']"):
                points.extend(vertices(element, frame(name) @ transform(element.find("pose"))))
        points = np.array(points)
        self.low = points.min(axis=0)
        self.high = points.max(axis=0)
        self.footprint = box(self.low[0], self.low[1], self.high[0], self.high[1])
        self.height = 0.115 + self.high[2]
        self.obstacles = []
        world = E.parse(root / "ros2_ws/src/robomaster_sim/worlds/robotics_lab.sdf").find("world")
        for model in world.findall("model"):
            for link in model.findall("link"):
                for collision in link.findall("collision"):
                    matrix = (
                        transform(model.find("pose"))
                        @ transform(link.find("pose"))
                        @ transform(collision.find("pose"))
                    )
                    xyz = vertices(collision, matrix)
                    if xyz[:, 2].max() <= 0.025 or xyz[:, 2].min() > self.height:
                        continue
                    self.obstacles.append((model.get("name"), MultiPoint(xyz[:, :2]).convex_hull))
        self.union = unary_union([p for _, p in self.obstacles])

    def at(self, x, y, yaw):
        return affinity.translate(
            affinity.rotate(self.footprint, yaw, origin=(0, 0), use_radians=True), x, y
        )

    def measure(self, x, y, yaw):
        footprint = self.at(x, y, yaw)
        name, polygon = min(self.obstacles, key=lambda item: footprint.distance(item[1]))
        return dict(
            clearance_m=footprint.distance(polygon),
            intersects=footprint.intersects(self.union),
            nearest=name,
        )

    def dimensions(self):
        return dict(
            min_xyz=self.low.tolist(),
            max_xyz=self.high.tolist(),
            width_m=float(self.high[1] - self.low[1]),
            length_m=float(self.high[0] - self.low[0]),
            height_above_floor_m=float(self.height),
            barrel_collision_present=False,
        )

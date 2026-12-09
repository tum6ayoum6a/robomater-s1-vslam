#!/usr/bin/env python3
"""Idempotent, deterministic visual texture on the foreground box; no collision changes."""

import random
import xml.etree.ElementTree as ET
from pathlib import Path


def main():
    world = Path(__file__).resolve().parents[1] / "worlds/room.sdf"
    tree = ET.parse(world)
    link = tree.getroot().find("world/model[@name='central_obstacle']/link")
    assert link is not None
    for visual in list(link.findall("visual")):
        if visual.get("name", "").startswith("feature_front_"):
            link.remove(visual)
    rng = random.Random(742)
    for i in range(120):
        visual = ET.SubElement(link, "visual", name=f"feature_front_{i}")
        ET.SubElement(
            visual, "pose"
        ).text = f"-.302 {rng.uniform(-0.42, 0.42):.5f} {rng.uniform(-0.37, 0.37):.5f} 0 0 0"
        box = ET.SubElement(ET.SubElement(visual, "geometry"), "box")
        ET.SubElement(
            box, "size"
        ).text = f".002 {rng.uniform(0.012, 0.055):.5f} {rng.uniform(0.012, 0.055):.5f}"
        color = rng.choice([".95 .95 .9 1", ".03 .04 .05 1", ".1 .35 .7 1", ".8 .65 .05 1"])
        material = ET.SubElement(visual, "material")
        ET.SubElement(material, "ambient").text = color
        ET.SubElement(material, "diffuse").text = color
    ET.indent(tree)
    tree.write(world, encoding="unicode")


if __name__ == "__main__":
    main()

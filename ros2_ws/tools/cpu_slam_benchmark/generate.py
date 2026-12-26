#!/usr/bin/env python3
"""Deterministic, CPU-rendered pinhole room; no ROS, Gazebo or downloaded assets."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def texture(seed, size=1024):
    rng = np.random.default_rng(seed)
    image = np.full((size, size), 165, np.uint8)
    # Unique world-fixed markings at several scales, not per-frame random noise.
    for _ in range(1400):
        x, y = rng.integers(0, size, 2)
        r = int(rng.integers(2, 17))
        cv2.rectangle(
            image, (int(x), int(y)), (int(x + r), int(y + r)), int(rng.integers(20, 245)), -1
        )
    for i in range(18):
        xy = tuple(map(int, rng.integers(40, size - 110, 2)))
        cv2.putText(image, f"{seed}:{i}", xy, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 30, 2, cv2.LINE_AA)
    return cv2.GaussianBlur(image, (3, 3), 0.45)


def scene():
    faces = []

    def face(p, u, v):
        faces.append(
            (
                np.array(p, np.float32),
                np.array(u, np.float32),
                np.array(v, np.float32),
                texture(100 + len(faces)),
            )
        )

    # 8 x 4 x 2.8 m room. Finite textured faces at distinct depths.
    face((-4, -2, 0), (8, 0, 0), (0, 4, 0))
    face((-4, -2, 2.8), (8, 0, 0), (0, 4, 0))
    face((-4, -2, 0), (8, 0, 0), (0, 0, 2.8))
    face((-4, 2, 0), (8, 0, 0), (0, 0, 2.8))
    face((-4, -2, 0), (0, 4, 0), (0, 0, 2.8))
    face((4, -2, 0), (0, 4, 0), (0, 0, 2.8))
    for x, y, dx, dy, h in [
        (-0.8, -0.4, 1.6, 0.8, 0.75),
        (-3.8, -1.9, 1, 0.5, 1.1),
        (2.5, 1.4, 0.8, 0.5, 0.9),
        (-2, 1.4, 0.65, 0.5, 1.4),
        (2.8, -1.8, 0.6, 0.45, 0.65),
    ]:
        face((x, y, 0), (dx, 0, 0), (0, 0, h))
        face((x, y + dy, 0), (dx, 0, 0), (0, 0, h))
        face((x, y, 0), (0, dy, 0), (0, 0, h))
        face((x + dx, y, 0), (0, dy, 0), (0, 0, h))
        face((x, y, h), (dx, 0, 0), (0, dy, 0))
    return faces


def render(faces, position, rotation, width=1280, height=720):
    focal = width / 2  # 90 degree horizontal FOV, zero distortion
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    rays = (
        np.stack(((xx - width / 2) / focal, (yy - height / 2) / focal, np.ones_like(xx)), axis=-1)
        @ rotation.T
    )
    depth = np.full((height, width), np.inf, np.float32)
    image = np.full((height, width), 120, np.uint8)
    for p, u, v, tex in faces:
        n = np.cross(u, v)
        denominator = rays @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.dot(p - position, n) / denominator
            # Dot products avoid a full HxWx3 intersection buffer per face.
            a = ((position - p) @ u + t * (rays @ u)) / (u @ u)
            b = ((position - p) @ v + t * (rays @ v)) / (v @ v)
        visible = (t > 0.05) & (t < depth) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)
        if not visible.any():
            continue
        map_x = np.nan_to_num(a, nan=-1, posinf=-1, neginf=-1) * (tex.shape[1] - 1)
        map_y = np.nan_to_num(b, nan=-1, posinf=-1, neginf=-1) * (tex.shape[0] - 1)
        sample = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        image[visible] = sample[visible]
        depth[visible] = t[visible]
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=600)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    args.output.mkdir(parents=True, exist_ok=True)
    faces = scene()
    records = []
    hashes = {"640x360": hashlib.sha256(), "1280x720": hashlib.sha256()}
    for name in hashes:
        (args.output / name).mkdir(exist_ok=True)
    for i in range(args.frames):
        theta = -np.pi / 2 + 2 * np.pi * i / (args.frames - 1)
        position = np.array((2.6 * np.cos(theta), 1.25 * np.sin(theta), 0.4), np.float32)
        yaw = np.arctan2(1.25 * np.cos(theta), -2.6 * np.sin(theta))
        # Optical axes: right, down, forward. Camera rigidly fixed, level.
        rotation = np.array(
            ((np.sin(yaw), 0, np.cos(yaw)), (-np.cos(yaw), 0, np.sin(yaw)), (0, -1, 0)), np.float32
        )
        big = render(faces, position, rotation)
        for name, image in (
            ("1280x720", big),
            ("640x360", cv2.resize(big, (640, 360), interpolation=cv2.INTER_AREA)),
        ):
            # Lossless input: compression artefacts do not bias the comparison.
            ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise RuntimeError("PNG encoding failed")
            (args.output / name / f"{i:06d}.png").write_bytes(encoded.tobytes())
            hashes[name].update(encoded)
        records.append([i / 30, *map(float, position), float(yaw)])
        if i % 30 == 0:
            print(f"Rendered {i}/{args.frames}", flush=True)
    np.savetxt(args.output / "truth.csv", records, delimiter=",", header="t,x,y,z,yaw", comments="")
    (args.output / "manifest.json").write_text(
        json.dumps(
            dict(
                frames=args.frames,
                fps=30,
                duration_s=(args.frames - 1) / 30,
                seed=100,
                renderer="numpy CPU ray-plane intersections + OpenCV remap",
                camera="pinhole, hfov=90deg, cx=w/2, cy=h/2, fx=fy=w/2, D=0",
                scene="8x4m textured room with 5 boxes, one closed elliptic lap",
                artificial_texture=True,
                imu=False,
                sha256={name: h.hexdigest() for name, h in hashes.items()},
            ),
            indent=2,
        )
        + "\n"
    )
    cv2.imwrite(str(args.output / "preview.jpg"), big)


if __name__ == "__main__":
    main()

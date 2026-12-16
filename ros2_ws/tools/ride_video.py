"""Optional lightweight video of actual ROS camera/map telemetry, not synthetic replay."""

import math
import time

import cv2
import numpy as np
from rclpy.time import Time


class RideVideo:
    def __init__(self, output):
        self.writer = cv2.VideoWriter(
            str(output / "ride.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (1280, 720)
        )
        if not self.writer.isOpened():
            raise RuntimeError("Cannot open video writer")
        self.start = time.monotonic()
        self.frames = 0
        self.points = []

    def frame(self, node):
        panel = np.full((720, 1280, 3), 28, np.uint8)
        rgb = node.images.get("rgb")
        if rgb is not None and rgb.encoding in ("rgb8", "bgr8"):
            image = (
                np.frombuffer(rgb.data, np.uint8)
                .reshape(rgb.height, rgb.step)[:, : rgb.width * 3]
                .reshape(rgb.height, rgb.width, 3)
            )
            if rgb.encoding == "rgb8":
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            panel[50:530, :640] = cv2.resize(image, (640, 480))
        grid = node.map
        if grid is not None:
            data = np.array(grid.data).reshape(grid.info.height, grid.info.width)
            raster = np.full((*data.shape, 3), 95, np.uint8)
            raster[data == 0] = (235, 235, 235)
            raster[data > 0] = (20, 20, 20)

            def pixel(x, y):
                return (
                    round((x - grid.info.origin.position.x) / grid.info.resolution),
                    round((y - grid.info.origin.position.y) / grid.info.resolution),
                )

            try:
                t = node.tf.lookup_transform("map", "base_link", Time()).transform
                self.points.append(pixel(t.translation.x, t.translation.y))
                if len(self.points) > 1:
                    cv2.polylines(
                        raster, [np.array(self.points, np.int32)], False, (30, 160, 240), 1
                    )
                q = t.rotation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                center = pixel(t.translation.x, t.translation.y)
                end = pixel(
                    t.translation.x + 0.3 * math.cos(yaw), t.translation.y + 0.3 * math.sin(yaw)
                )
                cv2.arrowedLine(raster, center, end, (30, 30, 240), 2)
            except Exception:
                pass
            # Fixed crop +/-4m around map origin: stable scale throughout the ride.
            cx, cy = pixel(0, 0)
            half = int(4 / grid.info.resolution)
            crop = raster[max(0, cy - half) : cy + half, max(0, cx - half) : cx + half]
            panel[50:690, 640:1280] = cv2.resize(
                np.flipud(crop), (640, 640), interpolation=cv2.INTER_NEAREST
            )
        loc = node.state.get("localization", {})
        inertial = node.state.get("inertial", {})
        lines = [
            "ACTUAL GAZEBO RGB / ROS MAP | camera + ToF + IMU + wheels",
            f"wall {time.monotonic() - self.start:.1f}s | sim {(rgb.header.stamp.sec + rgb.header.stamp.nanosec * 1e-9) if rgb is not None else 0.0:.1f}s",
            "stella: " + str(loc.get("stella", {}).get("state", "waiting")),
            "IMU calibrated: "
            + str(inertial.get("calibrated", False))
            + " | accel used: "
            + str(inertial.get("acceleration_fused", False)),
            "camera free cells: "
            + str(node.state.get("floor", {}).get("confirmed_camera_cells", 0)),
            "white: observed free | black: occupied | grey: unknown",
        ]
        for i, line in enumerate(lines):
            y = 28 if i == 0 else 560 + (i - 1) * 29
            cv2.putText(
                panel, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 230, 230), 1, cv2.LINE_AA
            )
        self.writer.write(panel)
        self.frames += 1

    def close(self):
        self.writer.release()

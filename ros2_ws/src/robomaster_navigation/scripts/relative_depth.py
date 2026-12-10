#!/usr/bin/env python3
"""Latest-frame GPU/CPU depth worker. It never processes TF or queues RGB history."""

import json
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from model_assets import validate
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from std_msgs.msg import String


class Depth(Node):
    def __init__(self):
        super().__init__("camera_relative_depth")
        self.model_path = Path(
            self.declare_parameter("model_path", "ros2_ws/assets/depth-anything-small").value
        )
        self.device = str(self.declare_parameter("device", "auto").value)
        self.max_fps = float(self.declare_parameter("max_fps", 2.0).value)
        self.max_age = float(self.declare_parameter("max_image_age_ros", 0.5).value)
        self.size = int(self.declare_parameter("input_size", 280).value)
        self.condition = threading.Condition()
        self.latest = None
        self.sequence = 0
        self.stopping = threading.Event()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pub = self.create_publisher(Image, "/perception/relative_depth", qos)
        self.debug = self.create_publisher(Image, "/perception/depth_debug", qos)
        self.status = self.create_publisher(String, "/perception/depth_status", 10)
        self.create_subscription(Image, "/camera/image_raw", self.receive, qos, raw=True)
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    def receive(self, serialized):
        with self.condition:
            self.sequence += 1
            self.latest = (self.sequence, serialized, time.monotonic())
            self.condition.notify()

    def announce(self, **kwargs):
        kwargs["updated_unix_s"] = time.time()
        self.status.publish(String(data=json.dumps(kwargs)))

    def work(self):
        try:
            validate(self.model_path)
            import torch
            from PIL import Image as PillowImage
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            torch.set_num_threads(1)
            device = (
                ("cuda" if torch.cuda.is_available() else "cpu")
                if self.device == "auto"
                else self.device
            )
            if device not in ("cpu", "cuda"):
                raise RuntimeError("device must be auto, cuda or cpu")
            processor = AutoImageProcessor.from_pretrained(
                str(self.model_path), local_files_only=True, use_fast=False
            )
            model = (
                AutoModelForDepthEstimation.from_pretrained(
                    str(self.model_path),
                    local_files_only=True,
                    use_safetensors=True,
                    trust_remote_code=False,
                )
                .eval()
                .to(device)
            )
            self.get_logger().info("Relative depth model ready on " + device)
            previous = 0
            next_frame = 0.0
            processed = 0
            while not self.stopping.is_set():
                delay = next_frame - time.monotonic()
                if delay > 0:
                    self.stopping.wait(delay)
                    continue
                with self.condition:
                    if self.latest is None or self.latest[0] == previous:
                        self.condition.wait(timeout=0.2)
                        continue
                    seq, serialized, received = self.latest
                previous = seq
                msg = deserialize_message(serialized, Image)
                age = (self.get_clock().now().nanoseconds * 1e-9) - (
                    msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                )
                if age < -0.1 or age > self.max_age or time.monotonic() - received > 1.5:
                    self.announce(state="stale_input", input_age_ros_s=age, device=device)
                    continue
                if msg.encoding not in ("rgb8", "bgr8"):
                    raise RuntimeError("Expected rectified RGB8/BGR8 camera image")
                rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
                rgb = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
                if msg.encoding == "bgr8":
                    rgb = rgb[..., ::-1]
                inputs = processor(
                    images=PillowImage.fromarray(rgb.copy()),
                    return_tensors="pt",
                    size={"height": self.size, "width": self.size},
                ).to(device)
                started = time.monotonic()
                with torch.inference_mode():
                    value = model(**inputs).predicted_depth
                    value = (
                        torch.nn.functional.interpolate(
                            value.unsqueeze(1),
                            size=(msg.height, msg.width),
                            mode="bicubic",
                            align_corners=False,
                        )[0, 0]
                        .float()
                        .cpu()
                        .numpy()
                    )
                age = (self.get_clock().now().nanoseconds * 1e-9) - (
                    msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                )
                next_frame = time.monotonic() + 1.0 / self.max_fps
                if age > self.max_age:
                    self.announce(state="late_result_dropped", input_age_ros_s=age, device=device)
                    continue
                result = Image()
                result.header = msg.header
                result.height, result.width = msg.height, msg.width
                result.encoding = "32FC1"
                result.step = msg.width * 4
                result.data = np.asarray(value, dtype="<f4").tobytes()
                self.pub.publish(result)
                processed += 1
                if self.debug.get_subscription_count():
                    lo, hi = np.percentile(value, [2, 98])
                    gray = np.clip((value - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
                    image = Image()
                    image.header = msg.header
                    image.height, image.width = msg.height, msg.width
                    image.encoding = "mono8"
                    image.step = msg.width
                    image.data = gray.tobytes()
                    self.debug.publish(image)
                self.announce(
                    state="ready",
                    device=device,
                    processed=processed,
                    input_age_ros_s=age,
                    inference_wall_ms=(time.monotonic() - started) * 1000,
                    received_frames=seq,
                    queue_capacity=1,
                )
        except Exception as error:
            if rclpy.ok():
                self.get_logger().error("Depth worker stopped: " + str(error))
                self.announce(state="error", reason=str(error))


def main():
    rclpy.init()
    node = Depth()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stopping.set()
        with node.condition:
            node.condition.notify_all()
        node.worker.join(timeout=3.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Experimental monocular-to-metric alignment anchored in wheel/IMU odometry.

Never consumes ground truth or ToF; visual_map remains scale-free and separate.
"""

import json
import math
import textwrap
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from localization_status import status_stage
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, JointState, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32, read_points
from similarity import fit_similarity
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from visualization_msgs.msg import Marker


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def matrix(pose):
    q, p = pose.orientation, pose.position
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    transform[:3, 3] = [p.x, p.y, p.z]
    return transform


def visual_innovation(metric_base, local_base, previous_correction=None):
    """Gate a sudden visual jump, allowing gradual accumulated wheel/gyro drift."""
    predicted = local_base if previous_correction is None else previous_correction @ local_base
    translation = float(np.linalg.norm(metric_base[:3, 3] - predicted[:3, 3]))
    rotation = metric_base[:3, :3] @ predicted[:3, :3].T
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return translation, abs(yaw)


class Alignment(Node):
    def __init__(self):
        super().__init__("metric_alignment")
        self.save_path = self.declare_parameter(
            "save_path", "artifacts/maps/landmarks_metric.ply"
        ).value
        self.tf_tolerance = float(self.declare_parameter("transform_tolerance", 0.3).value)
        self.max_fit_rmse = float(self.declare_parameter("max_fit_rmse", 0.04).value)
        self.rgb_count = self.odom_count = self.visual_count = 0
        self.raw_count = self.filtered_count = 0
        self.tracking = {}
        self.last_status_log = 0.0
        self.status_path = Path(
            self.declare_parameter("status_path", "artifacts/localization/latest.json").value
        ).resolve()
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.metric_points = None
        self.odom = deque(maxlen=1500)
        self.pairs = deque(maxlen=300)
        self.solution = None
        self.last_pair = None
        self.joints = None
        self.last_correction = None
        self.last_correction_matrix = None
        self.last_accepted_wall = 0.0
        self.last_accepted_ros = None
        self.last_visual_wall = 0.0
        self.last_odom_stamp = None
        self.reason = "Waiting for camera translation in two directions"
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status = self.create_publisher(String, "/localization/status", qos)
        self.marker = self.create_publisher(Marker, "/localization/status_marker", qos)
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, "/localization/visual_pose_metric", 10
        )
        self.cloud_pub = self.create_publisher(PointCloud2, "/localization/landmarks_metric", qos)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        self.create_subscription(
            String,
            "/visual_slam/tracking_status",
            lambda m: self.tracking.update(json.loads(m.data)),
            qos,
        )
        self.create_subscription(
            Image, "/camera/image_raw", self.on_rgb, qos_profile_sensor_data, raw=True
        )
        self.create_subscription(PointCloud2, "/visual_slam/landmarks", self.on_raw, qos)
        self.create_subscription(Odometry, "/odom", self.local, 50)
        self.create_subscription(Odometry, "/visual_slam/camera_pose", self.visual, 10)
        self.create_subscription(PointCloud2, "/visual_slam/landmarks_filtered", self.cloud, qos)
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
        self.create_service(Trigger, "/localization/reset_alignment", self.reset)
        self.create_service(Trigger, "/localization/save_metric_map", self.save_map)
        self.create_timer(0.5, self.report, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.create_timer(
            0.05, self.refresh_transform, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )

    def on_rgb(self, _serialized):
        self.rgb_count += 1

    def on_raw(self, msg):
        self.raw_count = msg.width * msg.height

    def local(self, msg):
        self.odom_count += 1
        t = stamp_seconds(msg.header.stamp)
        if self.last_odom_stamp is not None and t < self.last_odom_stamp:
            self.reset(None, Trigger.Response())
        self.last_odom_stamp = t
        self.odom.append((t, msg))

    def on_joints(self, msg):
        self.joints = (stamp_seconds(msg.header.stamp), dict(zip(msg.name, msg.position)))

    def centered(self, t):
        if self.joints is None or abs(t - self.joints[0]) > 0.3:
            return False
        return all(
            abs(self.joints[1].get(name, math.inf)) < 0.03
            for name in ("gimbal_yaw_link_joint", "gimbal_pitch_link_joint")
        )

    def visual(self, msg):
        self.visual_count += 1
        t = stamp_seconds(msg.header.stamp)
        if not self.odom or not self.centered(t):
            self.reason = "Waiting for odometry and measured centered turret"
            return
        _, odom = min(self.odom, key=lambda item: abs(item[0] - t))
        if abs(stamp_seconds(odom.header.stamp) - t) > 0.08:
            self.reason = "No synchronized odometry within 80 ms"
            return
        try:
            transform = self.buffer.lookup_transform("base_link", "camera_link", rclpy.time.Time())
            base_camera = np.eye(4)
            q, p = transform.transform.rotation, transform.transform.translation
            base_camera[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            base_camera[:3, 3] = [p.x, p.y, p.z]
            local_base = matrix(odom.pose.pose)
            local_camera = local_base @ base_camera
            visual_camera = matrix(msg.pose.pose)
        except (ValueError, TransformException) as error:
            self.reason = "Transform unavailable: " + str(error)
            return
        if not np.isfinite(visual_camera).all():
            return
        self.last_visual_wall = time.monotonic()
        if self.solution is None:
            if (
                self.last_pair is None
                or np.linalg.norm(local_camera[:3, 3] - self.last_pair) >= 0.025
            ):
                self.pairs.append((visual_camera[:3, 3].copy(), local_camera[:3, 3].copy()))
                self.last_pair = local_camera[:3, 3].copy()
            try:
                self.solution = fit_similarity(
                    [p[0] for p in self.pairs],
                    [p[1] for p in self.pairs],
                    max_rmse=self.max_fit_rmse,
                )
                self.get_logger().info(
                    f"Metric calibration accepted: scale={self.solution[0]:.5f} "
                    f"RMSE={self.solution[3]:.4f} m inliers={self.solution[4]}"
                )
            except ValueError as error:
                self.reason = str(error)
                return
        scale, rotation, translation, _, _ = self.solution
        metric_camera = np.eye(4)
        metric_camera[:3, :3] = rotation @ visual_camera[:3, :3]
        metric_camera[:3, 3] = scale * rotation @ visual_camera[:3, 3] + translation
        metric_base = metric_camera @ np.linalg.inv(base_camera)
        # Compare with the last accepted map/odom correction. Absolute disagreement
        # from wheel odometry can legitimately grow as SLAM corrects gradual drift.
        jump, yaw_jump = visual_innovation(metric_base, local_base, self.last_correction_matrix)
        if jump > 0.75:
            self.reason = (
                "Visual jump >0.75 m from last accepted correction; reset/recalibration required"
            )
            return
        if yaw_jump > 0.5:
            self.reason = "Visual heading jump >0.5 rad; reset/recalibration required"
            return
        correction = metric_base @ np.linalg.inv(local_base)
        yaw = Rotation.from_matrix(correction[:3, :3]).as_euler("xyz")[2]
        q = Rotation.from_euler("z", yaw).as_quat()
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = "map", "odom"
        tf.transform.translation.x, tf.transform.translation.y = map(float, correction[:2, 3])
        (
            tf.transform.rotation.x,
            tf.transform.rotation.y,
            tf.transform.rotation.z,
            tf.transform.rotation.w,
        ) = map(float, q)
        self.last_correction_matrix = np.eye(4)
        self.last_correction_matrix[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
        self.last_correction_matrix[:2, 3] = correction[:2, 3]
        self.last_correction = tf
        self.last_accepted_wall = time.monotonic()
        self.last_accepted_ros = stamp_seconds(msg.header.stamp)
        pose = PoseWithCovarianceStamped()
        pose.header = Header(stamp=msg.header.stamp, frame_id="map")
        pose.pose.pose.position.x, pose.pose.pose.position.y, pose.pose.pose.position.z = map(
            float, metric_base[:3, 3]
        )
        q = Rotation.from_matrix(metric_base[:3, :3]).as_quat()
        (
            pose.pose.pose.orientation.x,
            pose.pose.pose.orientation.y,
            pose.pose.pose.orientation.z,
            pose.pose.pose.orientation.w,
        ) = map(float, q)
        # Assumed output uncertainty, not calibrated sensor accuracy.
        for index in (0, 7, 14):
            pose.pose.covariance[index] = 0.04
        for index in (21, 28, 35):
            pose.pose.covariance[index] = 0.03
        self.pose_pub.publish(pose)
        self.reason = "Aligned; scale frozen until explicit reset"
        self.refresh_transform()

    def cloud(self, msg):
        self.filtered_count = msg.width * msg.height
        if self.solution is None or not self.reason.startswith("Aligned;"):
            return
        scale, rotation, translation, _, _ = self.solution
        points = list(read_points(msg, field_names=("x", "y", "z"), skip_nans=True))
        xyz = np.array([list(p) for p in points], dtype=float).reshape(-1, 3)
        transformed = scale * xyz @ rotation.T + translation
        self.metric_points = transformed.copy()
        header = msg.header
        header.frame_id = "map"
        self.cloud_pub.publish(create_cloud_xyz32(header, transformed.astype(np.float32)))

    def reset(self, _request, response):
        self.solution = None
        self.metric_points = None
        self.last_correction = None
        self.last_correction_matrix = None
        self.last_accepted_wall = 0.0
        self.last_accepted_ros = None
        self.last_visual_wall = 0.0
        self.pairs.clear()
        self.odom.clear()
        self.last_pair = None
        self.reason = "Alignment reset; move camera in two directions"
        from std_msgs.msg import Header

        self.cloud_pub.publish(
            create_cloud_xyz32(
                Header(stamp=self.get_clock().now().to_msg(), frame_id="map"),
                np.empty((0, 3), dtype=np.float32),
            )
        )
        response.success, response.message = True, self.reason
        return response

    def save_map(self, _request, response):
        if (
            self.metric_points is None
            or not len(self.metric_points)
            or not self.reason.startswith("Aligned;")
            or time.monotonic() - self.last_visual_wall > 2
        ):
            response.success, response.message = False, "No current aligned metric cloud"
            return response
        path = Path(self.save_path).expanduser().resolve()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            with temporary.open("w") as stream:
                stream.write(
                    "ply\nformat ascii 1.0\ncomment map units metres; wheel-anchored experimental scale\n"
                )
                stream.write(f"element vertex {len(self.metric_points)}\n")
                stream.write("property float x\nproperty float y\nproperty float z\nend_header\n")
                np.savetxt(stream, self.metric_points, fmt="%.9g")
            temporary.replace(path)
            response.success, response.message = True, str(path)
        except OSError as error:
            response.success, response.message = False, str(error)
        return response

    def navigation_usable(self):
        now_ros = self.get_clock().now().nanoseconds * 1e-9
        return (
            self.solution is not None
            and self.reason.startswith("Aligned;")
            and self.tracking.get("state") == "Tracking"
            and self.tracking.get("pose_valid", False)
            and self.last_correction is not None
            and self.last_accepted_ros is not None
            and 0 <= time.monotonic() - self.last_accepted_wall < 2.0
            and -0.05 <= now_ros - self.last_accepted_ros <= 0.5
        )

    def refresh_transform(self):
        # Hold a correction, not a camera pose. Publish at the current clock plus
        # a short horizon so an irregular SLAM callback cannot starve Nav2 TF.
        # Stale/rejected visual data, loss and reset stop the hold immediately.
        if not self.navigation_usable():
            return
        self.last_correction.header.stamp = (
            self.get_clock().now() + Duration(seconds=self.tf_tolerance)
        ).to_msg()
        self.broadcaster.sendTransform(self.last_correction)

    def report(self):
        report = {
            "updated_unix_s": time.time(),
            "aligned": self.solution is not None,
            "usable": self.navigation_usable(),
            "accepted_visual_age_ros_s": self.get_clock().now().nanoseconds * 1e-9
            - self.last_accepted_ros
            if self.last_accepted_ros is not None
            else None,
            "reason": self.reason,
            "pairs": len(self.pairs),
            "visual_age_wall_s": time.monotonic() - self.last_visual_wall
            if self.last_visual_wall
            else None,
        }
        if self.solution is not None:
            report.update(
                scale_to_m=self.solution[0], fit_rmse_m=self.solution[3], inliers=self.solution[4]
            )
        metric_count = len(self.metric_points) if self.metric_points is not None else 0
        stage, hint = status_stage(
            self.rgb_count,
            self.odom_count,
            self.visual_count,
            report["aligned"],
            report["usable"],
            metric_count,
        )
        report.update(
            stage=stage,
            hint=hint,
            rgb_messages=self.rgb_count,
            odometry_messages=self.odom_count,
            visual_pose_messages=self.visual_count,
            raw_points=self.raw_count,
            filtered_points=self.filtered_count,
            metric_points=metric_count,
        )
        report["stella"] = self.tracking.copy()
        encoded = json.dumps(report)
        self.status.publish(String(data=encoded))
        temporary = self.status_path.with_suffix(".tmp")
        try:
            temporary.write_text(encoded + "\n")
            temporary.replace(self.status_path)
        except OSError as error:
            self.get_logger().warning("Cannot save localization diagnostics: " + str(error))
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns, marker.id, marker.type, marker.action = (
            "localization_status",
            0,
            Marker.TEXT_VIEW_FACING,
            Marker.ADD,
        )
        marker.pose.position.z = 0.8
        marker.pose.orientation.w = 1.0
        marker.scale.z = 0.12
        marker.color.r = 0.2 if stage == "ready" else 1.0
        marker.color.g, marker.color.b, marker.color.a = 0.9, 0.2, 1.0
        marker.text = (
            f"{stage} | RGB {self.rgb_count} | poses {self.visual_count}\n"
            f"stella {self.tracking.get('state', 'waiting')} | ORB {self.tracking.get('keypoints', 0)} | processed {self.tracking.get('processed_frames', 0)}\n"
            f"points raw/filtered/metric: {self.raw_count}/{self.filtered_count}/{metric_count} | pairs {len(self.pairs)}/20\n"
            + "\n".join(textwrap.wrap(hint + "; " + self.reason, width=64))
        )
        self.marker.publish(marker)
        if time.monotonic() - self.last_status_log > 5:
            self.get_logger().info("Localization status: " + encoded)
            self.last_status_log = time.monotonic()


def main():
    rclpy.init()
    node = Alignment()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

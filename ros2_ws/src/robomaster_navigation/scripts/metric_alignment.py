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
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from heading_fusion import HeadingFusion
from localization_status import status_stage
from map_anchors import MapAnchors, visual_camera_prior
from map_stability import MapStability
from metric_filter import select_metric
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as TrajectoryPath
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, Imu, JointState, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud, create_cloud_xyz32, read_points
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
        self.heading_enabled = bool(self.declare_parameter("heading_fusion_enabled", True).value)
        self.heading_parameters = dict(
            time_constant=float(self.declare_parameter("heading_time_constant", 30.0).value),
            max_correction_rate=math.radians(
                float(self.declare_parameter("heading_max_rate_deg_s", 0.2).value)
            ),
            max_innovation=math.radians(
                float(self.declare_parameter("heading_max_innovation_deg", 8.0).value)
            ),
        )
        self.heading_filter = HeadingFusion(**self.heading_parameters)
        self.heading_diagnostics = {}
        self.map_stability = MapStability()
        self.map_epoch = 0
        self.imu = deque(maxlen=2000)
        self.metric_minimum = int(self.declare_parameter("metric_min_observations", 3).value)
        self.metric_radius = float(self.declare_parameter("metric_radius_m", 0.15).value)
        self.metric_neighbors = int(self.declare_parameter("metric_min_neighbors", 3).value)
        self.map_anchors = MapAnchors()
        self.anchor_rebases = 0
        self.metric_filter_stats = {}
        self.first_fault = None
        self.last_received_visual_wall = 0.0
        self.last_received_visual_ros = None
        self.pose_innovation = {}
        self.rejected_poses = 0
        self.relocalization_requests = 0
        self.last_relocalization_wall = 0.0
        self.last_accepted_local = None
        self.relocalization_status = "not requested"
        self.rgb_count = self.odom_count = self.visual_count = 0
        self.raw_count = self.filtered_count = 0
        self.tracking = {}
        self.camera_floor = {}
        self.last_status_log = 0.0
        self.status_path = Path(
            self.declare_parameter("status_path", "artifacts/localization/latest.json").value
        ).resolve()
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.metric_points = None
        self.odom = deque(maxlen=1500)
        self.pairs = deque(maxlen=300)
        self.calibration_targets = {}
        self.trajectory_sub = None
        self.optimized_trajectory_stamp = None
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
        self.raw_metric_cloud_pub = self.create_publisher(
            PointCloud2, "/localization/landmarks_metric_raw", qos
        )
        self.relocalization_pub = self.create_publisher(
            PoseStamped, "/visual_slam/relocalize_camera_pose", 1
        )
        self.create_subscription(
            String,
            "/visual_slam/relocalization_status",
            lambda m: setattr(self, "relocalization_status", m.data),
            10,
        )
        self.raw_pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, "/localization/visual_pose_raw_metric", 10
        )
        self.cloud_pub = self.create_publisher(PointCloud2, "/localization/landmarks_metric", qos)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        self.create_subscription(
            String,
            "/visual_slam/tracking_status",
            self.on_tracking,
            qos,
        )
        self.create_subscription(
            Image, "/camera/image_raw", self.on_rgb, qos_profile_sensor_data, raw=True
        )
        self.create_subscription(PointCloud2, "/visual_slam/landmarks", self.on_raw, qos)
        self.create_subscription(Odometry, "/odom", self.local, 50)
        self.create_subscription(Imu, "/imu/data", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(
            String,
            "/perception/floor_status",
            lambda m: setattr(self, "camera_floor", json.loads(m.data)),
            10,
        )
        # Keep the newest visual result; replaying an old pose backlog cannot
        # improve current TF and needlessly competes with wheel/IMU callbacks.
        self.create_subscription(Odometry, "/visual_slam/camera_pose", self.visual, 1)
        self.subscribe_trajectory()
        self.create_subscription(PointCloud2, "/visual_slam/landmarks_filtered", self.cloud, qos)
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
        self.create_service(Trigger, "/localization/reset_alignment", self.reset)
        self.create_service(Trigger, "/localization/save_metric_map", self.save_map)
        self.create_timer(0.2, self.recover_lost, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.create_timer(0.5, self.report, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.create_timer(
            0.05, self.refresh_transform, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )

    def on_tracking(self, msg):
        previous = self.tracking.get("state")
        self.tracking.update(json.loads(msg.data))
        if (
            previous == "Tracking"
            and self.tracking.get("state") == "Initializing"
            and self.solution is not None
        ):
            self.reset(None, Trigger.Response())

    def recover_lost(self):
        """Recovery must also run when stella produces no pose at all."""
        if self.solution is None or self.tracking.get("state") != "Lost" or not self.odom:
            return
        t, odom = self.odom[-1]
        now = self.get_clock().now().nanoseconds * 1e-9
        if not 0 <= now - t < 0.15 or not self.centered(t):
            return
        if not self.imu or min(abs(stamp - t) for stamp, _ in self.imu) > 0.08:
            return
        try:
            transform = self.buffer.lookup_transform("base_link", "camera_link", rclpy.time.Time())
            q, p = transform.transform.rotation, transform.transform.translation
            base_camera = np.eye(4)
            base_camera[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            base_camera[:3, 3] = [p.x, p.y, p.z]
            self.maybe_relocalize(matrix(odom.pose.pose), base_camera, odom.header.stamp, lost=True)
        except (ValueError, TransformException):
            return

    def reject_pose(self, reason):
        self.rejected_poses += 1
        self.reason = reason
        if self.first_fault is None:
            self.first_fault = {
                "reason": reason,
                "stamp_ros_s": self.last_received_visual_ros,
                "innovation": self.pose_innovation.copy(),
            }
            self.report()

    def maybe_relocalize(self, local_base, base_camera, stamp, lost=False):
        # This requests native feature matching; it never publishes an accepted
        # pose itself. Limit dead-reckoning priors to a short, bounded interval.
        t = stamp_seconds(stamp)
        anchors = self.map_anchors.diagnostics
        if (
            (self.rejected_poses < 3 and not lost)
            or self.relocalization_requests >= 2
            or self.last_accepted_ros is None
            or not 0 < t - self.last_accepted_ros < 5.0
            or self.last_correction_matrix is None
            or self.last_accepted_local is None
            or time.monotonic() - self.last_relocalization_wall < 3.0
            or anchors.get("state") != "anchors consistent"
            or anchors.get("common_ids", 0) < 50
            or np.linalg.norm(local_base[:3, 3] - self.last_accepted_local[:3, 3]) > 1.0
        ):
            return
        estimate = visual_camera_prior(
            self.solution, self.last_correction_matrix, local_base, base_camera
        )
        msg = PoseStamped()
        msg.header.frame_id = "visual_map"
        msg.header.stamp = stamp
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, estimate[:3, 3])
        q = Rotation.from_matrix(estimate[:3, :3]).as_quat()
        (
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        ) = map(float, q)
        self.relocalization_pub.publish(msg)
        self.relocalization_requests += 1
        self.last_relocalization_wall = time.monotonic()
        self.get_logger().warning(
            "Requested visual relocalization using bounded wheel/IMU camera prior"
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

    def subscribe_trajectory(self):
        if self.trajectory_sub is None:
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.trajectory_sub = self.create_subscription(
                TrajectoryPath, "/visual_slam/optimized_trajectory", self.on_trajectory, qos
            )

    def on_trajectory(self, msg):
        if self.solution is not None:
            return
        pairs = []
        last_target = None
        for pose in msg.poses:
            target = self.calibration_targets.get(round(stamp_seconds(pose.header.stamp), 6))
            if target is None or (
                last_target is not None and np.linalg.norm(target - last_target) < 0.025
            ):
                continue
            p = pose.pose.position
            source = np.array([p.x, p.y, p.z], dtype=float)
            if not np.isfinite(source).all():
                continue
            pairs.append((source, target.copy()))
            last_target = target
        # Replace stale frame poses with the entire latest optimized snapshot.
        self.pairs.clear()
        self.pairs.extend(pairs)
        self.optimized_trajectory_stamp = stamp_seconds(msg.header.stamp)

    def on_imu(self, msg):
        if all(
            math.isfinite(v)
            for v in (msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z)
        ):
            self.imu.append((stamp_seconds(msg.header.stamp), float(msg.angular_velocity.z)))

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
        was_usable = self.navigation_usable()
        self.visual_count += 1
        self.last_received_visual_wall = time.monotonic()
        self.last_received_visual_ros = stamp_seconds(msg.header.stamp)
        t = stamp_seconds(msg.header.stamp)
        if not self.odom or not self.centered(t):
            self.reason = "Waiting for odometry and measured centered turret"
            return
        _, odom = min(self.odom, key=lambda item: abs(item[0] - t))
        if abs(stamp_seconds(odom.header.stamp) - t) > 0.08:
            self.reason = "No synchronized odometry within 80 ms"
            return
        if self.heading_enabled:
            if not self.imu or min(abs(stamp - t) for stamp, _ in self.imu) > 0.08:
                self.reason = "No synchronized IMU within 80 ms"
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
            self.calibration_targets[round(t, 6)] = local_camera[:3, 3].copy()
            if len(self.calibration_targets) > 4000:
                self.calibration_targets.pop(next(iter(self.calibration_targets)))
            try:
                candidate = fit_similarity(
                    [p[0] for p in self.pairs],
                    [p[1] for p in self.pairs],
                    max_rmse=self.max_fit_rmse,
                )
                # A low position residual alone can accept a weak, nearly
                # collinear initialization with the wrong ground-plane tilt.
                # The initial body attitude must also agree with wheel/IMU.
                attitude = candidate[1] @ visual_camera[:3, :3] @ local_camera[:3, :3].T
                attitude_error = Rotation.from_matrix(attitude).magnitude()
                if attitude_error > math.radians(3.0):
                    raise ValueError("Initial visual attitude differs from wheel/IMU by >3 deg")
                self.solution = candidate
                if self.trajectory_sub is not None:
                    self.destroy_subscription(self.trajectory_sub)
                    self.trajectory_sub = None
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
        raw_metric_base = metric_base.copy()
        raw_pose = PoseWithCovarianceStamped()
        raw_pose.header = Header(stamp=msg.header.stamp, frame_id="map")
        (
            raw_pose.pose.pose.position.x,
            raw_pose.pose.pose.position.y,
            raw_pose.pose.pose.position.z,
        ) = map(float, raw_metric_base[:3, 3])
        rq = Rotation.from_matrix(raw_metric_base[:3, :3]).as_quat()
        (
            raw_pose.pose.pose.orientation.x,
            raw_pose.pose.pose.orientation.y,
            raw_pose.pose.pose.orientation.z,
            raw_pose.pose.pose.orientation.w,
        ) = map(float, rq)
        # Conservative diagnostic uncertainty, not a calibrated sensor model.
        for index in (0, 7, 14):
            raw_pose.pose.covariance[index] = 0.04
        for index in (21, 28, 35):
            raw_pose.pose.covariance[index] = 0.03
        self.raw_pose_pub.publish(raw_pose)
        # Compare with the last accepted map/odom correction. Absolute disagreement
        # from wheel odometry can legitimately grow as SLAM corrects gradual drift.
        jump, yaw_jump = visual_innovation(metric_base, local_base, self.last_correction_matrix)
        self.pose_innovation = {"translation_m": jump, "yaw_deg": math.degrees(yaw_jump)}
        if jump > 0.75:
            self.reject_pose(
                "Visual jump >0.75 m from last accepted correction; waiting for landmark consensus"
            )
            self.maybe_relocalize(local_base, base_camera, msg.header.stamp)
            return
        if yaw_jump > 0.5:
            self.reject_pose("Visual heading jump >0.5 rad; waiting for landmark consensus")
            self.maybe_relocalize(local_base, base_camera, msg.header.stamp)
            return
        visual_yaw = math.atan2(raw_metric_base[1, 0], raw_metric_base[0, 0])
        local_yaw = math.atan2(local_base[1, 0], local_base[0, 0])
        fused_yaw, yaw_accepted, yaw_error = visual_yaw, True, 0.0
        if self.heading_enabled:
            fused_yaw, yaw_accepted, yaw_error = self.heading_filter.update(
                visual_yaw, local_yaw, t
            )
        self.heading_diagnostics = {
            "enabled": self.heading_enabled,
            "imu_odom_yaw_rad": local_yaw,
            "visual_yaw_rad": visual_yaw,
            "fused_yaw_rad": fused_yaw,
            "visual_innovation_deg": math.degrees(yaw_error),
            "yaw_accepted": yaw_accepted,
            "rejected": self.heading_filter.rejected,
            "raw_map_odom_yaw_rad": math.atan2(
                math.sin(visual_yaw - local_yaw), math.cos(visual_yaw - local_yaw)
            ),
        }
        if not yaw_accepted:
            self.reject_pose("Visual yaw inconsistent with IMU; localization paused")
            self.maybe_relocalize(local_base, base_camera, msg.header.stamp)
            return
        if self.heading_enabled:
            metric_base[:3, :3] = Rotation.from_euler("z", fused_yaw).as_matrix()
            # Preserve the camera position while applying the correct lever arm
            # with the gyro-supported body orientation.
            metric_base[:3, 3] = metric_camera[:3, 3] - metric_base[:3, :3] @ base_camera[:3, 3]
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
        self.first_fault = None
        self.rejected_poses = 0
        self.relocalization_requests = 0
        self.last_accepted_local = local_base.copy()
        self.reason = "Aligned; scale frozen except verified landmark gauge recovery"
        self.refresh_transform()
        if not was_usable and self.navigation_usable():
            self.report()

    def cloud(self, msg):
        self.filtered_count = msg.width * msg.height
        if self.solution is None:
            return
        points = read_points(msg, skip_nans=False).reshape(-1)
        xyz = np.column_stack([points[name] for name in ("x", "y", "z")]).astype(float)
        has_ids = {"landmark_id", "observations"}.issubset(points.dtype.names)
        if has_ids and self.tracking.get("state") == "Tracking":
            candidate = self.map_anchors.propose(
                points["landmark_id"], xyz, points["observations"], self.solution
            )
            if candidate is not None:
                self.solution = candidate
                self.anchor_rebases += 1
                self.map_epoch += 1
                self.map_stability = MapStability()
                self.get_logger().warning(
                    "Recovered visual map gauge from persistent landmark consensus"
                )
                self.report()
        scale, rotation, translation, _, _ = self.solution
        transformed = scale * xyz @ rotation.T + translation
        header = Header(stamp=msg.header.stamp, frame_id="map")
        raw = points.copy()
        for axis, name in enumerate(("x", "y", "z")):
            raw[name] = transformed[:, axis]
        # Continue diagnostic/source data during a rejected pose; usability stays false.
        self.raw_metric_cloud_pub.publish(create_cloud(header, msg.fields, raw))
        if has_ids:
            if self.map_stability.observe(
                points["landmark_id"], transformed, points["observations"]
            ):
                self.map_epoch += 1
                self.get_logger().warning("Landmark geometry revised; invalidating obstacle map")
                self.report()
            if (
                self.map_stability.ready
                and self.reason.startswith("Aligned;")
                and self.map_anchors.common_count(points["landmark_id"]) < 50
            ):
                self.map_anchors.reference(
                    points["landmark_id"], transformed, points["observations"]
                )
        keep = select_metric(
            transformed,
            points["observations"],
            self.metric_minimum,
            self.metric_radius,
            self.metric_neighbors,
        )
        self.metric_points = transformed[keep].copy()
        self.metric_filter_stats = {
            "input": len(points),
            "output": int(keep.sum()),
            "min_observations": self.metric_minimum,
            "radius_m": self.metric_radius,
            "min_neighbors": self.metric_neighbors,
        }
        self.cloud_pub.publish(create_cloud(header, msg.fields, raw[keep]))

    def reset(self, _request, response):
        self.solution = None
        self.metric_points = None
        self.last_correction = None
        self.last_correction_matrix = None
        self.last_accepted_wall = 0.0
        self.last_accepted_ros = None
        self.last_visual_wall = 0.0
        self.pairs.clear()
        self.calibration_targets.clear()
        self.optimized_trajectory_stamp = None
        self.subscribe_trajectory()
        self.odom.clear()
        self.last_pair = None
        self.heading_filter = HeadingFusion(**self.heading_parameters)
        self.heading_diagnostics = {}
        self.map_anchors = MapAnchors()
        self.rejected_poses = self.relocalization_requests = 0
        self.last_accepted_local = None
        self.first_fault = None
        self.imu.clear()
        self.map_stability = MapStability()
        self.map_epoch += 1
        self.reason = "Alignment reset; move camera in two directions"
        from std_msgs.msg import Header

        self.cloud_pub.publish(
            create_cloud_xyz32(
                Header(stamp=self.get_clock().now().to_msg(), frame_id="map"),
                np.empty((0, 3), dtype=np.float32),
            )
        )
        self.report()
        response.success, response.message = True, self.reason
        return response

    def save_map(self, _request, response):
        if (
            self.metric_points is None
            or not len(self.metric_points)
            or not self.navigation_usable()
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
            and self.map_stability.ready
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
            "calibration_source": "optimized_frame_trajectory",
            "optimized_trajectory_stamp_s": self.optimized_trajectory_stamp,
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
        report["camera_floor"] = self.camera_floor.copy()
        report["heading"] = self.heading_diagnostics.copy()
        report["map_revision"] = self.map_epoch
        report["map_anchors"] = self.map_anchors.diagnostics.copy()
        report["map_rebases"] = self.anchor_rebases
        report["relocalization_requests"] = self.relocalization_requests
        report["relocalization_status"] = self.relocalization_status
        report["metric_filter"] = self.metric_filter_stats.copy()
        report["pose_innovation"] = self.pose_innovation.copy()
        report["first_fault"] = self.first_fault
        report["visual_received_age_wall_s"] = (
            time.monotonic() - self.last_received_visual_wall
            if self.last_received_visual_wall
            else None
        )
        report["visual_input_age_ros_s"] = (
            self.get_clock().now().nanoseconds * 1e-9 - self.last_received_visual_ros
            if self.last_received_visual_ros is not None
            else None
        )
        report["map_stability"] = self.map_stability.details.copy()
        if (
            self.solution is not None
            and self.reason.startswith("Aligned;")
            and not self.map_stability.ready
            and self.tracking.get("state") == "Tracking"
            and time.monotonic() - self.last_accepted_wall < 2.0
        ):
            report["stage"] = "map_settling"
            report["reason"] = "Waiting for stable landmark geometry"
            report["hint"] = "SLAM is revising landmarks; navigation waits for stable snapshots"
        encoded = json.dumps(report)
        self.status.publish(String(data=encoded))
        temporary = self.status_path.with_suffix(".tmp")
        try:
            temporary.write_text(encoded + "\n")
            temporary.replace(self.status_path)
        except OSError as error:
            self.get_logger().warning("Cannot save localization diagnostics: " + str(error))
        stage, hint = report["stage"], report["hint"]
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
        if self.camera_floor:
            floor = self.camera_floor
            marker.text += "\n" + "\n".join(
                textwrap.wrap(
                    f"camera map: {floor.get('state')} | free cells {floor.get('confirmed_camera_cells', 0)} | "
                    + str(floor.get("reason", "floor evidence accepted")),
                    width=64,
                )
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

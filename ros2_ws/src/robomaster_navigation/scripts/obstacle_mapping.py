#!/usr/bin/env python3
"""Portable sensor-only obstacle mapping; no simulator or ground-truth inputs."""

import json
import math
import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from floor_geometry import (
    fit_inverse_depth,
    floor_mask,
    floor_plane_depth,
    obstruction_mask,
    projected_floor_cells,
    propagate_visual_pose,
    visible_floor_landmarks,
)
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.msg import Path as TrajectoryPath
from observation_history import ObservationHistory, planar, se2
from obstacle_grid import ObstacleGrid
from rcl_interfaces.msg import SetParametersResult
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2, Range
from sensor_msgs_py.point_cloud2 import read_points_numpy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener


class Mapping(Node):
    def __init__(self):
        super().__init__("obstacle_mapping")
        self.camera_enabled = bool(self.declare_parameter("camera_map_enabled", False).value)
        self.camera_range = float(self.declare_parameter("camera_max_range_m", 2.0).value)
        self.mask_path = str(self.declare_parameter("camera_mask", "").value)
        self.camera_info = None
        self.raw_poses = deque(maxlen=500)
        self.imu_samples = deque(maxlen=500)
        self.pending_depth = deque(maxlen=2)
        self.metric_xyz = None
        self.metric_stamp = None
        self.barrel_mask = None
        self.last_floor_reason = None
        self.floor_geometry = {}
        self.grid = ObstacleGrid()
        self.history_limit = int(self.declare_parameter("history_max_bytes", 256 * 1024**2).value)
        self.history_directory = Path(
            str(self.declare_parameter("history_directory", "artifacts/maps/sessions").value)
        ).resolve()
        self.history = self.new_history()
        self.map_session = None
        self.trajectory = {}
        self.trajectory_stamp = None
        self.expected_trajectory_stamp = None
        self.rebuild_pending = False
        self.rebuild_job = None
        self.rebuild_reason = "initial map"
        self.last_visual_xyz = None
        self.tof_mapping_enabled = bool(self.declare_parameter("tof_mapping_enabled", False).value)
        self.add_on_set_parameters_callback(self.configure_tof_mapping)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.map_revision = None
        self.built_revision = None
        self.revision_stamp = None
        self.usable = False
        self.status_wall = 0.0
        self.odom = None
        self.floor_z = None
        self.last_range_wall = 0.0
        self.pending_odom = deque(maxlen=100)
        self.pending_range = deque(maxlen=100)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(OccupancyGrid, "/obstacles/map", qos)
        self.navigation_map = self.create_publisher(OccupancyGrid, "/navigation/map", qos)
        self.tof_map = self.create_publisher(OccupancyGrid, "/obstacles/tof_map", qos)
        self.visual_map = self.create_publisher(OccupancyGrid, "/obstacles/visual_map", qos)
        self.source_status = self.create_publisher(String, "/obstacles/source_status", qos)
        self.create_subscription(String, "/localization/status", self.status, qos)
        self.create_subscription(
            TrajectoryPath,
            "/localization/optimized_camera_trajectory",
            self.optimized_trajectory,
            qos,
        )
        self.create_subscription(
            Odometry, "/odom", lambda msg: self.pending_odom.append((time.monotonic(), msg)), 10
        )
        self.create_subscription(
            Range,
            "/tof/range",
            lambda msg: self.pending_range.append((time.monotonic(), msg)),
            qos_profile_sensor_data,
        )
        self.create_subscription(PointCloud2, "/localization/landmarks_metric", self.cloud, qos)
        if self.camera_enabled:
            self.create_subscription(
                PointCloud2, "/localization/landmarks_metric_raw", self.raw_metric_cloud, qos
            )
        self.floor_status = self.create_publisher(String, "/perception/floor_status", 10)
        self.floor_debug = self.create_publisher(
            Image, "/perception/floor_mask", qos_profile_sensor_data
        )
        if self.camera_enabled:
            self.create_subscription(
                CameraInfo,
                "/camera/camera_info",
                lambda m: setattr(self, "camera_info", m),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                PoseWithCovarianceStamped,
                "/localization/visual_pose_validated_raw_metric",
                lambda m: self.raw_poses.append(m),
                20,
            )
            self.create_subscription(
                Imu, "/imu/data", lambda m: self.imu_samples.append(m), qos_profile_sensor_data
            )
            self.create_subscription(
                Image,
                "/perception/relative_depth",
                lambda m: self.pending_depth.append((time.monotonic(), m)),
                qos_profile_sensor_data,
            )
        self.create_service(Trigger, "/obstacles/save_map", self.save)
        self.create_service(Trigger, "/obstacles/reset_map", self.reset)
        self.create_timer(1.0, self.publish, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.create_timer(0.05, self.drain, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def new_history(self):
        return ObservationHistory(
            self.history_directory / (uuid.uuid4().hex + ".sqlite3"), self.history_limit
        )

    def archive_history(self, reason, snapshot=None):
        self.history.flush()
        stamps = np.array(sorted(self.trajectory), dtype=float)
        poses = np.array([self.trajectory[t] for t in stamps], dtype=float).reshape(-1, 3)
        target = (
            self.history.path.with_suffix(".snapshot.npz") if snapshot is None else Path(snapshot)
        )
        np.savez_compressed(
            target,
            stamps=stamps,
            poses=poses,
            grid=self.grid.data(),
            resolution=self.grid.resolution,
            origin=self.grid.origin,
            floor_z=np.nan if self.floor_z is None else self.floor_z,
        )
        self.history.path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    reason=reason,
                    map_session=self.map_session,
                    map_revision=self.map_revision,
                    grid_revision=self.built_revision,
                    rebuild_pending=self.rebuild_pending,
                    trajectory_stamp_s=self.trajectory_stamp,
                    observations=self.history.count,
                    updated_unix_s=time.time(),
                    snapshot=str(target),
                    same_slam_session_required=True,
                ),
                indent=2,
            )
        )

    def anchor_for(self, stamp):
        if not self.trajectory:
            return None
        closest = min(self.trajectory, key=lambda t: abs(t - stamp))
        if abs(closest - stamp) > 1.5:
            return None
        return closest, self.trajectory[closest]

    def remember(self, kind, stamp, sensor_pose, payload):
        anchor = self.anchor_for(stamp)
        if anchor is None:
            return False
        return self.history.append(kind, stamp, *anchor, sensor_pose, payload)

    def optimized_trajectory(self, msg):
        if msg.header.frame_id != "map":
            return
        poses = {}
        try:
            for pose in msg.poses:
                q, p = pose.pose.orientation, pose.pose.position
                yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
                value = np.array([p.x, p.y, yaw])
                if not np.isfinite(value).all():
                    return
                poses[round(self.seconds(pose.header.stamp), 6)] = value
        except ValueError:
            return
        self.trajectory = poses
        self.trajectory_stamp = self.seconds(msg.header.stamp)
        if self.rebuild_pending and self.rebuild_job is not None and self.rebuild_job.missing:
            self.rebuild_job = None  # Retry missing anchors; keep active snapshots immutable.

    def rebuild_step(self):
        if not self.rebuild_pending or not self.localization_ready():
            return
        if (
            self.expected_trajectory_stamp is None
            or self.trajectory_stamp != self.expected_trajectory_stamp
        ):
            self.rebuild_reason = "waiting for optimized trajectory of current revision"
            return
        if self.rebuild_job is None:
            self.rebuild_job = self.history.rebuild(
                self.trajectory,
                resolution=self.grid.resolution,
                size=self.grid.n * self.grid.resolution,
                tof_enabled=self.tof_mapping_enabled,
            )
        if self.rebuild_job.missing:
            self.rebuild_reason = "waiting for historical frame anchors"
            return
        if self.rebuild_job.done or self.rebuild_job.step():
            if self.last_visual_xyz is None:
                self.rebuild_reason = "waiting for refined landmark snapshot"
                return
            grid = self.rebuild_job.grid
            if self.last_visual_xyz is not None and self.floor_z is not None:
                grid.landmarks(self.last_visual_xyz, self.floor_z)
            self.grid = grid  # Atomic swap: never publish a partially rebuilt map.
            self.built_revision = self.map_revision
            self.history.last_body = None
            self.rebuild_job = None
            self.rebuild_pending = False
            self.rebuild_reason = "ready"
            self.get_logger().info("Obstacle grid rebuilt from retained observations")
        else:
            self.rebuild_reason = "reprojecting retained observations"

    def drain(self):
        self.rebuild_step()
        if not self.ready():
            return
        for queue, frame, handler in (
            (self.pending_odom, "base_link", self.odometry),
            (self.pending_range, None, self.range),
        ):
            while queue:
                received, msg = queue[0]
                if time.monotonic() - received > 2.0:
                    queue.popleft()
                    continue
                try:
                    self.pose(frame or msg.header.frame_id, msg.header.stamp)
                except TransformException:
                    break  # Visual map TF lags odom/ToF; retry without inventing timestamps.
                queue.popleft()
                handler(msg)
        if getattr(self, "camera_enabled", False):
            while self.pending_depth:
                received, msg = self.pending_depth.popleft()
                if time.monotonic() - received > 1.5:
                    continue
                try:
                    self.process_depth(msg)
                except TransformException:
                    self.pending_depth.appendleft((received, msg))
                    break
                except (ValueError, OSError) as error:
                    self.floor_report(state="waiting", reason=str(error))
                    debug = Image()
                    debug.header = msg.header
                    debug.height, debug.width = msg.height, msg.width
                    debug.encoding, debug.step = "mono8", msg.width
                    debug.data = bytes(msg.height * msg.width)
                    self.floor_debug.publish(debug)

    def clear_camera_state(self):
        self.pending_depth.clear()
        self.raw_poses.clear()
        self.metric_xyz = self.metric_stamp = None

    @staticmethod
    def seconds(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    @staticmethod
    def transform_matrix(transform):
        q, p = transform.rotation, transform.translation
        result = np.eye(4)
        result[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        result[:3, 3] = [p.x, p.y, p.z]
        return result

    def floor_report(self, **data):
        data["geometry"] = self.floor_geometry.copy()
        data["updated_unix_s"] = time.time()
        data["map_revision"] = self.map_revision
        data.setdefault("confirmed_camera_cells", int((self.grid.camera_votes >= 2).sum()))
        self.floor_status.publish(String(data=json.dumps(data)))
        reason = data.get("reason", data.get("state"))
        if reason != self.last_floor_reason:
            self.get_logger().info("Camera floor: " + str(reason))
            self.last_floor_reason = reason

    def process_depth(self, msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        t = self.seconds(msg.header.stamp)
        self.floor_geometry = {"frame_stamp_ros_s": t}
        if not -0.1 <= now - t <= 0.5:
            raise ValueError("relative depth timestamp stale")
        info = self.camera_info
        if info is None or info.width != msg.width or info.height != msg.height:
            raise ValueError("waiting for matching CameraInfo")
        if info.header.frame_id != msg.header.frame_id:
            raise ValueError("CameraInfo optical frame mismatch")
        if any(abs(d) > 1e-8 for d in info.d):
            raise ValueError("camera input must be rectified (D=0)")
        k = np.asarray(info.k, dtype=float).reshape(3, 3)
        if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("invalid camera intrinsics")
        if self.metric_xyz is None or abs(t - self.metric_stamp) > 1.0:
            raise ValueError("waiting for fresh metric landmarks")
        if not self.raw_poses or not self.imu_samples:
            raise ValueError("waiting for visual pose and IMU")
        pose = min(self.raw_poses, key=lambda m: abs(self.seconds(m.header.stamp) - t))
        imu = min(self.imu_samples, key=lambda m: abs(self.seconds(m.header.stamp) - t))
        if (
            abs(self.seconds(pose.header.stamp) - t) > 0.25
            or abs(self.seconds(imu.header.stamp) - t) > 0.1
        ):
            raise ValueError("camera/pose/IMU not synchronized")
        acceleration = np.array(
            [imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z]
        )
        angular = np.array([imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z])
        if imu.header.frame_id != "base_link":
            base_imu = self.transform_matrix(
                self.tf.lookup_transform(
                    "base_link", imu.header.frame_id, Time.from_msg(imu.header.stamp)
                ).transform
            )
            acceleration = base_imu[:3, :3] @ acceleration
            angular = base_imu[:3, :3] @ angular
        if not 8.0 < np.linalg.norm(acceleration) < 12.0 or np.linalg.norm(acceleration[:2]) > 1.2:
            raise ValueError("flat-floor assumption invalid or acceleration too large")
        if abs(angular[2]) > 0.6:
            raise ValueError("turn too fast for reliable floor evidence")
        base_opt = self.transform_matrix(
            self.tf.lookup_transform(
                "base_link", msg.header.frame_id, Time.from_msg(msg.header.stamp)
            ).transform
        )
        fused_opt = self.transform_matrix(self.pose(msg.header.frame_id, msg.header.stamp))
        base = self.transform_matrix(self.pose("base_link", msg.header.stamp))
        q, p = pose.pose.pose.orientation, pose.pose.pose.position
        raw_base = np.eye(4)
        raw_base[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        raw_base[:3, 3] = [p.x, p.y, p.z]
        delta_s = t - self.seconds(pose.header.stamp)
        if abs(delta_s) > 1e-6:
            local_then = self.transform_matrix(
                self.tf.lookup_transform(
                    "odom", "base_link", Time.from_msg(pose.header.stamp)
                ).transform
            )
            local_now = self.transform_matrix(
                self.tf.lookup_transform(
                    "odom", "base_link", Time.from_msg(msg.header.stamp)
                ).transform
            )
            raw_base = propagate_visual_pose(raw_base, local_then, local_now, delta_s)
        self.floor_geometry["visual_pose_delta_s"] = delta_s
        self.floor_geometry["motion_compensated"] = abs(delta_s) > 1e-6
        raw_opt = raw_base @ base_opt
        if msg.encoding != "32FC1" or msg.is_bigendian:
            raise ValueError("expected little-endian float relative depth")
        relative = np.frombuffer(msg.data, dtype="<f4").reshape(msg.height, msg.step // 4)[
            :, : msg.width
        ]
        if self.barrel_mask is None:
            from PIL import Image as PillowImage

            mask = np.array(PillowImage.open(self.mask_path).convert("L"))
            if mask.shape != relative.shape:
                raise ValueError("camera exclusion mask resolution mismatch")
            self.barrel_mask = mask
        floor_z = base[2, 3] - 0.115
        camera_points = visible_floor_landmarks(
            self.metric_xyz,
            raw_opt,
            k,
            relative.shape,
            floor_z,
            diagnostics=self.floor_geometry,
            visibility_mask=self.barrel_mask,
        )
        if not len(camera_points):
            raise ValueError(
                "no visible floor anchors; translate while viewing textured floor; free-space update paused"
            )
        camera_points = floor_plane_depth(camera_points, fused_opt, floor_z)
        fit = fit_inverse_depth(relative, camera_points, k)
        fit["source"] = "slam_floor_rays_and_known_ground_plane"
        mask = floor_mask(
            relative, fit, k, fused_opt, floor_z, self.barrel_mask, max_range=self.camera_range
        )
        obstruction = obstruction_mask(relative, fit, k, fused_opt, floor_z, self.barrel_mask)
        yy, xx, free, blocked = projected_floor_cells(
            self.grid,
            mask,
            k,
            fused_opt,
            floor_z,
            base[:2, 3],
            self.camera_range,
            visibility_mask=self.barrel_mask,
            obstruction=obstruction,
        )
        used = free | blocked
        if not used.any():
            raise ValueError("no projectable floor or obstruction patches")
        world_xy = np.column_stack(
            [self.grid.x[yy[used], xx[used]], self.grid.y[yy[used], xx[used]]]
        )
        sensor = planar(fused_opt)
        local_xy = (world_xy - sensor[:2]) @ se2(sensor)[:2, :2]
        payload = np.column_stack(
            [
                local_xy,
                np.where(blocked[used], -1, 1),
                np.full(len(local_xy), -sensor[2]),
                np.full(len(local_xy), self.grid.resolution),
            ]
        )
        if not self.remember("camera", t, sensor, payload):
            raise ValueError("waiting for camera history anchor or history storage limit reached")
        self.grid.camera_observation(yy, xx, free, fused_opt[:2, 3], blocked=blocked)
        debug = Image()
        debug.header = msg.header
        debug.height, debug.width = msg.height, msg.width
        debug.encoding = "mono8"
        debug.step = msg.width
        debug.data = (mask.astype(np.uint8) * 255).tobytes()
        self.floor_debug.publish(debug)
        self.floor_report(
            state="ready",
            fit=fit,
            floor_pixels=int(mask.sum()),
            visible_ground_cells=len(yy),
            candidate_cells=int(free.sum()),
            obstructed_cells=int(blocked.sum()),
            confirmed_camera_cells=int((self.grid.camera_votes >= 2).sum()),
            camera_range_m=self.camera_range,
        )

    def status(self, msg):
        data = json.loads(msg.data)
        revision = data.get("map_revision")
        session = data.get("map_session")
        if self.map_session is not None and session != self.map_session:
            # A true SLAM/clock reset has no proven transform to the old map.
            # Archive the old journal; never merge unrelated coordinate systems.
            self.archive_history("new SLAM session")
            self.history.close()
            self.history = self.new_history()
            self.grid = ObstacleGrid()
            self.floor_z = None
            self.built_revision = None
            self.rebuild_job = None
            self.rebuild_pending = False
            self.pending_odom.clear()
            self.pending_range.clear()
            self.last_visual_xyz = None
            self.clear_camera_state()
            self.trajectory = {}
            self.trajectory_stamp = None
            self.get_logger().warning("New SLAM session; previous observations archived")
        if revision is not None and self.map_revision is not None and revision != self.map_revision:
            self.rebuild_pending = self.history.count > 0
            self.rebuild_job = None
            self.pending_odom.clear()
            self.pending_range.clear()
            if self.camera_enabled:
                self.clear_camera_state()
            self.last_visual_xyz = None
            self.rebuild_reason = "waiting for refined geometry"
            self.get_logger().info(
                "Visual map revised; retaining grid until observation replay completes"
            )
        self.map_session = session
        self.map_revision = revision
        self.revision_stamp = data.get("map_revision_stamp_s")
        self.expected_trajectory_stamp = data.get("map_trajectory_stamp_s")
        self.usable = data.get("usable", False)
        self.status_wall = time.monotonic()

    def localization_ready(self):
        return self.usable and time.monotonic() - self.status_wall < 2.0

    def ready(self):
        return self.localization_ready() and not self.rebuild_pending and not self.history.full

    def map_ready(self):
        return (
            self.ready() and self.built_revision == self.map_revision and self.floor_z is not None
        )

    def pose(self, frame, stamp):
        return self.tf.lookup_transform("map", frame, Time.from_msg(stamp)).transform

    def odometry(self, msg):
        self.odom = msg
        if not self.ready():
            return
        try:
            t = self.pose("base_link", msg.header.stamp)
        except TransformException:
            return
        q = t.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        # base_link lies above the floor; measured robot geometry, not world ground truth.
        self.floor_z = t.translation.z - 0.115
        sensor = np.array([t.translation.x, t.translation.y, yaw])
        last = self.history.last_body
        if (
            last is not None
            and np.linalg.norm(sensor[:2] - last[:2]) < 0.025
            and abs(math.atan2(math.sin(yaw - last[2]), math.cos(yaw - last[2]))) < math.radians(3)
        ):
            return
        if self.remember("body", self.seconds(msg.header.stamp), sensor, np.empty((0,))):
            self.grid.footprint(*sensor)
            self.history.last_body = sensor
            self.built_revision = self.map_revision

    def configure_tof_mapping(self, parameters):
        values = [p.value for p in parameters if p.name == "tof_mapping_enabled"]
        if any(type(value) is not bool for value in values):
            return SetParametersResult(successful=False, reason="tof_mapping_enabled must be bool")
        if values:
            self.tof_mapping_enabled = values[-1]
            if not self.tof_mapping_enabled:
                self.grid.tof[:] = False
                self.pending_range.clear()
            if self.rebuild_pending:
                self.rebuild_job = None
        return SetParametersResult(successful=True)

    def range(self, msg):
        if not self.tof_mapping_enabled:
            return
        if time.monotonic() - self.last_range_wall < 0.2:
            return
        self.last_range_wall = time.monotonic()
        if (
            not self.ready()
            or not math.isfinite(msg.range)
            or not msg.min_range <= msg.range < msg.max_range
        ):
            return
        try:
            t = self.pose(msg.header.frame_id, msg.header.stamp)
        except TransformException:
            return
        q = t.rotation
        # Reject tilted beams: a floor echo is not a vertical obstacle.
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        if abs(pitch) > 0.05:
            return
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        sensor = np.array([t.translation.x, t.translation.y, yaw])
        if self.remember(
            "tof", self.seconds(msg.header.stamp), sensor, [msg.range, msg.field_of_view]
        ):
            self.grid.range_arc(*sensor, msg.range, msg.field_of_view)

    def raw_metric_cloud(self, msg):
        if self.ready() and msg.header.frame_id == "map":
            self.metric_xyz = read_points_numpy(msg, field_names=("x", "y", "z")).astype(float)
            self.metric_stamp = self.seconds(msg.header.stamp)

    def cloud(self, msg):
        if self.localization_ready() and self.floor_z is not None and msg.header.frame_id == "map":
            if (
                self.revision_stamp is not None
                and self.seconds(msg.header.stamp) < self.revision_stamp - 1e-6
            ):
                return
            xyz = read_points_numpy(msg, field_names=("x", "y", "z"))
            self.last_visual_xyz = xyz.copy()
            if not self.rebuild_pending:
                self.grid.landmarks(xyz, self.floor_z)

    def publish(self):
        if self.floor_z is None:
            return  # No map frame before the first accepted metric pose.
        msg = OccupancyGrid()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = self.grid.resolution
        msg.info.width = msg.info.height = self.grid.n
        msg.info.origin.position.x = msg.info.origin.position.y = self.grid.origin
        msg.info.origin.orientation.w = 1.0
        grid = self.grid.data()
        msg.data = grid.ravel().tolist()
        self.pub.publish(msg)
        # Nav2 MPPI may treat NO_INFORMATION as traversable when tracking unknown.
        # Preserve the true tri-state map for RViz/export, but forbid unknown in
        # both navigation costmaps instead of relying solely on the command gate.
        msg.data = (
            (np.where(grid < 0, 100, grid) if self.map_ready() else np.full_like(grid, 100))
            .astype(np.int8)
            .ravel()
            .tolist()
        )
        self.navigation_map.publish(msg)
        for publisher, source in (
            (self.tof_map, self.grid.tof),
            (self.visual_map, self.grid.visual),
        ):
            msg.data = np.where(source, 100, -1).astype(np.int8).ravel().tolist()
            publisher.publish(msg)
        counts = self.grid.source_counts()
        counts.update(
            tof_mapping_enabled=self.tof_mapping_enabled,
            map_revision=self.map_revision,
            map_session=self.map_session,
            map_ready=self.map_ready(),
            grid_revision=self.built_revision,
            history_observations=self.history.count,
            history_bytes=self.history.bytes,
            history_full=self.history.full,
            history_path=str(self.history.path),
            rebuild_pending=self.rebuild_pending,
            rebuild_reason=self.rebuild_reason,
            rebuild_processed=0 if self.rebuild_job is None else self.rebuild_job.processed,
            rebuild_missing_anchors=0
            if self.rebuild_job is None
            else len(self.rebuild_job.missing),
            updated_unix_s=time.time(),
        )
        self.source_status.publish(String(data=json.dumps(counts)))

    def reset(self, request, response):
        self.archive_history("manual map reset")
        self.history.close()
        self.history = self.new_history()
        self.rebuild_job = None
        self.rebuild_pending = False
        self.last_visual_xyz = None
        self.grid = ObstacleGrid()
        self.floor_z = None
        self.built_revision = None
        if self.camera_enabled:
            self.clear_camera_state()
        response.success, response.message = (
            True,
            "Grid reset; reset after SLAM/alignment reset as well",
        )
        return response

    def save(self, request, response):
        path = Path("artifacts/maps/obstacles").resolve()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if self.rebuild_pending:
                raise OSError("Map refinement pending; old display retained, export paused")
            self.archive_history("map saved", path.with_suffix(".observations.npz"))
            self.history.backup(str(path.with_suffix(".observations.sqlite3")))
            grid = self.grid.data()
            image = np.where(grid < 0, 205, np.where(grid == 0, 254, 0)).astype("uint8")
            path.with_suffix(".pgm").write_bytes(
                f"P5\n{self.grid.n} {self.grid.n}\n255\n".encode() + np.flipud(image).tobytes()
            )
            path.with_suffix(".yaml").write_text(
                f"image: obstacles.pgm\nmode: trinary\nresolution: {self.grid.resolution}\norigin: [{self.grid.origin}, {self.grid.origin}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
            )
            response.success, response.message = True, str(path.with_suffix(".yaml"))
        except OSError as error:
            response.success, response.message = False, str(error)
        return response


def main():
    rclpy.init()
    node = Mapping()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.archive_history("mapper shutdown")
        node.history.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

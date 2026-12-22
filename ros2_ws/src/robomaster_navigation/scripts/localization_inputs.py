#!/usr/bin/env python3
"""Prepare wheel velocities and calibrated, gravity-compensated IMU for the local EKF."""

import copy
import json
import math

import numpy as np
import rclpy
from inertial import Inertial
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import String
from wheel_slip import WheelSlipMonitor


class Inputs(Node):
    def __init__(self):
        super().__init__("localization_inputs")
        self.wheel_variance = self.declare_parameter("wheel_velocity_variance", 0.0025).value
        self.gyro_variance = self.declare_parameter("gyro_variance", 0.0004).value
        if not all(math.isfinite(v) and v > 0 for v in (self.wheel_variance, self.gyro_variance)):
            raise ValueError("Covariance variances must be finite and positive")
        self.accel_variance = self.declare_parameter("acceleration_variance", 0.04).value
        if not math.isfinite(self.accel_variance) or self.accel_variance <= 0:
            raise ValueError("Positive acceleration variance required")
        self.slip_enabled = bool(self.declare_parameter("wheel_slip_enabled", True).value)
        self.slip = WheelSlipMonitor(
            threshold=float(self.declare_parameter("wheel_slip_yaw_threshold", 0.08).value),
            confirmation=float(self.declare_parameter("wheel_slip_confirmation_s", 0.15).value),
            release=float(self.declare_parameter("wheel_slip_release_s", 0.5).value),
        )
        self.last_gyro_stamp, self.last_gyro = -math.inf, 0.0
        self.last_wheel_status = -math.inf
        self.wheel_status_pub = self.create_publisher(String, "/localization/wheel_status", 10)
        self.inertial = Inertial()
        self.wheel_stationary = False
        self.wheel_stamp = -math.inf
        self.last_status = -math.inf
        self.status_pub = self.create_publisher(String, "/localization/inertial_status", 10)
        self.wheel_pub = self.create_publisher(Odometry, "/localization/wheel_input", 10)
        self.imu_pub = self.create_publisher(Imu, "/localization/imu_input", 10)
        self.create_subscription(Odometry, "/wheel/odometry", self.wheel, qos_profile_sensor_data)
        self.create_subscription(Imu, "/imu/data", self.imu, qos_profile_sensor_data)

    def wheel(self, msg):
        if not all(
            math.isfinite(v)
            for v in (msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.angular.z)
        ):
            return
        self.wheel_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.wheel_stationary = (
            math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y) < 0.01
            and abs(msg.twist.twist.angular.z) < 0.015
        )
        slipping = (
            self.slip.update(
                self.wheel_stamp,
                msg.twist.twist.linear.x,
                msg.twist.twist.linear.y,
                msg.twist.twist.angular.z,
                self.last_gyro_stamp,
                self.last_gyro,
            )
            if self.slip_enabled
            else False
        )
        if (
            self.wheel_stamp - self.last_wheel_status >= 0.1
            or self.wheel_stamp < self.last_wheel_status
        ):
            self.last_wheel_status = self.wheel_stamp
            self.wheel_status_pub.publish(
                String(
                    data=json.dumps(
                        dict(
                            stamp_ros_s=self.wheel_stamp,
                            slipping=slipping,
                            wheel_fused=True,
                            wheel_reliable=not slipping,
                            events=self.slip.events,
                            yaw_rate_discrepancy_rad_s=self.slip.discrepancy,
                            reason="wheel/gyro inconsistency; stop to release"
                            if slipping
                            else "no angular slip detected",
                        )
                    )
                )
            )
        # Keep the bounded wheel/IMU estimator running. Blind IMU integration after
        # dropping wheel observations was worse during the sustained-contact test.
        # The navigation guard stops on the diagnostic instead.
        out = copy.deepcopy(msg)
        out.child_frame_id = "base_link"
        out.twist.covariance = [0.0] * 36
        out.twist.covariance[0] = out.twist.covariance[7] = self.wheel_variance
        self.wheel_pub.publish(out)

    def imu(self, msg):
        # This adapter requires an IMU mounted at base_link, FLU, acceleration
        # including gravity. A hardware bridge must transform axes/units first.
        if msg.header.frame_id != "base_link":
            return
        a = np.array(
            [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z]
        )
        w = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        if not np.isfinite(w).all() or msg.angular_velocity_covariance[0] < 0:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        stationary = abs(t - self.wheel_stamp) < 0.1 and self.wheel_stationary
        acceleration_available = np.isfinite(a).all() and msg.linear_acceleration_covariance[0] >= 0
        result = self.inertial.update(a, w, t, stationary) if acceleration_available else None
        out = copy.deepcopy(msg)
        out.orientation_covariance[0] = -1.0
        out.linear_acceleration_covariance = [-1.0] + [0.0] * 8
        out.angular_velocity_covariance = [0.0] * 9
        for i in (0, 4, 8):
            out.angular_velocity_covariance[i] = self.gyro_variance
        corrected = w - self.inertial.bias if self.inertial.ready else w
        out.angular_velocity.x, out.angular_velocity.y, out.angular_velocity.z = map(
            float, corrected
        )
        self.last_gyro_stamp = t
        self.last_gyro = float(corrected[2])
        accepted = False
        if result is not None:
            linear, corrected = result
            out.angular_velocity.x, out.angular_velocity.y, out.angular_velocity.z = map(
                float, corrected
            )
            accepted = np.linalg.norm(linear) < 4.0
            if accepted:
                out.linear_acceleration.x, out.linear_acceleration.y, out.linear_acceleration.z = (
                    map(float, linear)
                )
                out.linear_acceleration_covariance = [0.0] * 9
                for i in (0, 4, 8):
                    out.linear_acceleration_covariance[i] = self.accel_variance
        self.imu_pub.publish(out)
        if t - self.last_status >= 0.5 or t < self.last_status:
            self.last_status = t
            status = String()
            status.data = json.dumps(
                dict(
                    calibrated=self.inertial.ready,
                    acceleration_fused=bool(accepted),
                    gyro_bias_rad_s=self.inertial.bias.tolist(),
                    linear_acceleration_m_s2=None if result is None else result[0].tolist(),
                    stamp_ros_s=t,
                    stationary=bool(stationary),
                )
            )
            self.status_pub.publish(status)


def main():
    rclpy.init()
    node = Inputs()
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

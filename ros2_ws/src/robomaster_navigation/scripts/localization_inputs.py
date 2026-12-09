#!/usr/bin/env python3
"""Supply explicit, configurable simulation covariance assumptions to the local EKF."""

import copy
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


class Inputs(Node):
    def __init__(self):
        super().__init__("localization_inputs")
        self.wheel_variance = self.declare_parameter("wheel_velocity_variance", 0.0025).value
        self.gyro_variance = self.declare_parameter("gyro_variance", 0.0004).value
        if not all(math.isfinite(v) and v > 0 for v in (self.wheel_variance, self.gyro_variance)):
            raise ValueError("Covariance variances must be finite and positive")
        self.wheel_pub = self.create_publisher(Odometry, "/localization/wheel_input", 10)
        self.imu_pub = self.create_publisher(Imu, "/localization/imu_input", 10)
        self.create_subscription(Odometry, "/wheel/odometry", self.wheel, qos_profile_sensor_data)
        self.create_subscription(Imu, "/imu/data", self.imu, qos_profile_sensor_data)

    def wheel(self, msg):
        if not all(math.isfinite(v) for v in (msg.twist.twist.linear.x, msg.twist.twist.linear.y)):
            return
        out = copy.deepcopy(msg)
        out.child_frame_id = "base_link"
        out.twist.covariance = [0.0] * 36
        out.twist.covariance[0] = out.twist.covariance[7] = self.wheel_variance
        self.wheel_pub.publish(out)

    def imu(self, msg):
        if not math.isfinite(msg.angular_velocity.z):
            return
        out = copy.deepcopy(msg)
        out.orientation_covariance[0] = -1.0
        out.linear_acceleration_covariance[0] = -1.0
        out.angular_velocity_covariance = [0.0] * 9
        out.angular_velocity_covariance[8] = self.gyro_variance
        self.imu_pub.publish(out)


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

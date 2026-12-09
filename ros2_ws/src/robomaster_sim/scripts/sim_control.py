#!/usr/bin/env python3
"""Bounded cmd_vel watchdog and initial Chassis Lead / centered turret for simulation."""

import math
import time

import rclpy
from geometry_msgs.msg import Twist, Vector3
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from std_msgs.msg import Empty, Float64, String


class SimControl(Node):
    def __init__(self):
        super().__init__("robomaster_sim_control")
        self.velocity = Twist()
        self.last_command = 0.0
        self.mode = "chassis_lead"
        self.yaw = self.pitch = 0.0
        self.cmd = self.create_publisher(Twist, "/sim/cmd_vel", 10)
        self.yaw_pub = self.create_publisher(Float64, "/gimbal/yaw/target", 10)
        self.pitch_pub = self.create_publisher(Float64, "/gimbal/pitch/target", 10)
        self.state_pub = self.create_publisher(String, "/robot/mode/state", 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_velocity, 10)
        self.create_subscription(Vector3, "/gimbal/command", self.on_gimbal, 10)
        self.create_subscription(String, "/robot/mode", self.on_mode, 10)
        self.create_subscription(Empty, "/gimbal/recenter", self.recenter, 10)
        # ROS clock is simulated, but command lease uses monotonic wall time.
        self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_velocity(self, message):
        values = (message.linear.x, message.linear.y, message.angular.z)
        if not all(math.isfinite(value) for value in values):
            self.velocity = Twist()
            self.last_command = 0.0
            return
        self.velocity = Twist()
        self.velocity.linear.x = max(-0.4, min(0.4, values[0]))
        self.velocity.linear.y = max(-0.4, min(0.4, values[1]))
        self.velocity.angular.z = max(-0.8, min(0.8, values[2]))
        self.last_command = time.monotonic()

    def on_gimbal(self, message):
        if math.isfinite(message.y) and math.isfinite(message.z):
            self.pitch = max(-0.35, min(0.61, message.y))
            if self.mode == "free":
                self.yaw = max(-4.36, min(4.36, message.z))

    def on_mode(self, message):
        if message.data in ("free", "chassis_lead"):
            self.mode = message.data
            if self.mode == "chassis_lead":
                self.yaw = 0.0
        else:
            self.get_logger().warning(
                "Simulation supports free/chassis_lead; gimbal_lead not implemented"
            )

    def recenter(self, _message):
        self.yaw = self.pitch = 0.0

    def tick(self):
        self.cmd.publish(self.velocity if time.monotonic() - self.last_command < 0.3 else Twist())
        self.yaw_pub.publish(Float64(data=self.yaw))
        self.pitch_pub.publish(Float64(data=self.pitch))
        self.state_pub.publish(String(data=self.mode))


def main():
    rclpy.init()
    node = SimControl()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Drive a one-metre square for visual SLAM initialization; Ctrl+C stops."""

import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


def main():
    rclpy.init()
    node = Node("robomaster_drive_square")
    pub = node.create_publisher(Twist, "/cmd_vel", 10)
    time.sleep(1)
    try:
        for x, y in [(0.2, 0.0), (0.0, 0.2), (-0.2, 0.0), (0.0, -0.2)]:
            command = Twist()
            command.linear.x = x
            command.linear.y = y
            end = time.monotonic() + 5
            while time.monotonic() < end:
                pub.publish(command)
                rclpy.spin_once(node, timeout_sec=0.05)
            pub.publish(Twist())
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

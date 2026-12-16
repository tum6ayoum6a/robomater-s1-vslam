#!/usr/bin/env python3
"""Activate Nav2 once localization, current TF and an observed map are ready."""

import json
import time

import rclpy
from lifecycle_msgs.srv import GetState
from nav2_msgs.srv import ManageLifecycleNodes
from nav_msgs.msg import OccupancyGrid
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

SERVERS = ("controller_server", "planner_server", "behavior_server", "bt_navigator")


def readiness(status, status_age, map_age, transform_age):
    if status_age > 2.0 or not status.get("usable", False):
        return "waiting for fresh usable localization"
    if map_age > 3.0:
        return "waiting for fresh navigation map"
    if transform_age is None or not -0.5 <= transform_age <= 0.3:
        return "waiting for current map/base_link TF"
    return ""


def activation_command(states):
    if all(s == "active" for s in states):
        return None
    if all(s == "unconfigured" for s in states):
        return ManageLifecycleNodes.Request.STARTUP
    if all(s == "inactive" for s in states):
        return ManageLifecycleNodes.Request.RESUME
    return ManageLifecycleNodes.Request.RESET


class Startup(Node):
    def __init__(self):
        super().__init__("navigation_startup")
        self.status = {}
        self.status_wall = self.map_wall = -float("inf")
        self.stable_since = None
        self.next_attempt = 0.0
        self.completed = False
        self.pending = None
        self.queries = None
        self.last_message = None
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(String, "/navigation/startup_status", qos)
        self.create_subscription(String, "/localization/status", self.localization, qos)
        self.create_subscription(OccupancyGrid, "/navigation/map", self.map, qos)
        self.manager = self.create_client(
            ManageLifecycleNodes, "/lifecycle_manager_sensor_navigation/manage_nodes"
        )
        self.lifecycle_clients = {
            name: self.create_client(GetState, "/" + name + "/get_state") for name in SERVERS
        }
        self.create_timer(0.2, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def announce(self, message):
        if message != self.last_message:
            self.pub.publish(String(data=message))
            self.get_logger().info(message)
            self.last_message = message

    def localization(self, msg):
        self.status = json.loads(msg.data)
        self.status_wall = time.monotonic()

    def map(self, msg):
        if msg.info.width and msg.info.height:
            self.map_wall = time.monotonic()

    def tick(self):
        if self.completed:
            return  # Do not undo a subsequent operator pause or lifecycle shutdown.
        now = time.monotonic()
        if self.pending is not None:
            future, command = self.pending
            if not future.done():
                return  # Never queue conflicting lifecycle transitions.
            self.pending = None
            try:
                success = future.result().success
            except Exception as error:
                success = False
                self.announce("Nav2 lifecycle call failed: " + str(error))
            self.next_attempt = now + (1.0 if success else 10.0)
            self.stable_since = None
            self.announce(
                "Nav2 transition completed; verifying states"
                if success
                else "Nav2 transition failed; will retry after readiness"
            )
        age = None
        try:
            transform = self.buffer.lookup_transform("map", "base_link", Time())
            age = (
                self.get_clock().now() - Time.from_msg(transform.header.stamp)
            ).nanoseconds * 1e-9
        except TransformException:
            pass
        reason = readiness(self.status, now - self.status_wall, now - self.map_wall, age)
        if reason:
            self.stable_since = None
            self.queries = None
            self.announce(reason)
            return
        if self.stable_since is None:
            self.stable_since = now
        if now - self.stable_since < 2.0 or now < self.next_attempt:
            return
        if not self.manager.service_is_ready() or not all(
            c.service_is_ready() for c in self.lifecycle_clients.values()
        ):
            self.announce("waiting for Nav2 lifecycle services")
            return
        if self.queries is None:
            self.queries = [c.call_async(GetState.Request()) for c in self.lifecycle_clients.values()]
            return
        if not all(f.done() for f in self.queries):
            return
        try:
            states = [f.result().current_state.label for f in self.queries]
        except Exception:
            self.queries = None
            self.next_attempt = now + 10.0
            return
        self.queries = None
        command = activation_command(states)
        if command is None:
            self.completed = True
            self.announce("Nav2 active after localization readiness")
            return
        if any(s not in ("active", "inactive", "unconfigured") for s in states):
            self.next_attempt = now + 5.0
            self.announce("waiting for stable Nav2 lifecycle states: " + str(states))
            return
        request = ManageLifecycleNodes.Request()
        request.command = command
        self.announce(
            "Requesting Nav2 lifecycle transition " + str(command) + " from " + str(states)
        )
        self.pending = (self.manager.call_async(request), command)


def main():
    rclpy.init()
    node = Startup()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Gate every public navigation goal on fresh localization; cancel on tracking loss."""

import json
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


class Gateway(Node):
    def __init__(self):
        super().__init__("navigation_gateway")
        self.localization = {}
        self.status_wall = 0.0
        self.busy = False
        self.active = self.downstream = None
        self.cancel_sent = False
        self.interrupted = False
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.diagnostic = self.create_publisher(String, "/navigation/goal_status", qos)
        self.create_subscription(String, "/localization/status", self.status, qos)
        group = ReentrantCallbackGroup()
        self.client = ActionClient(
            self, NavigateToPose, "/navigation/navigate_to_pose", callback_group=group
        )
        self.server = ActionServer(
            self,
            NavigateToPose,
            "/navigate_to_pose",
            execute_callback=self.execute,
            goal_callback=self.accept,
            cancel_callback=lambda handle: CancelResponse.ACCEPT,
            callback_group=group,
        )
        self.public_client = ActionClient(
            self, NavigateToPose, "/navigate_to_pose", callback_group=group
        )
        self.create_subscription(PoseStamped, "/goal_pose", self.rviz_goal, 10)
        self.create_timer(0.1, self.monitor, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def announce(self, text):
        self.diagnostic.publish(String(data=text))
        self.get_logger().info(text)

    def status(self, msg):
        self.localization = json.loads(msg.data)
        self.status_wall = time.monotonic()

    def unavailable(self):
        if time.monotonic() - self.status_wall > 2.0:
            return "localization status stale"
        if not self.localization.get("usable", False):
            return self.localization.get("reason", "localization unavailable")
        try:
            latest = self.buffer.lookup_transform("map", "base_link", Time())
        except TransformException:
            return "current map/base_link TF unavailable"
        age = (self.get_clock().now() - Time.from_msg(latest.header.stamp)).nanoseconds * 1e-9
        if age > 0.3 or age < -0.5:
            return "current map/base_link TF stale or clock mismatch"
        return ""

    def accept(self, request):
        reason = self.unavailable()
        if reason or self.busy or not self.client.server_is_ready():
            self.announce(
                "Goal rejected: "
                + (
                    reason
                    or ("another goal active; cancel it first" if self.busy else "Nav2 not ready")
                )
            )
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    def rviz_goal(self, pose):
        # Native bt_navigator does not subscribe to this public topic: all RViz
        # and action-client requests must pass through the same gate.
        goal = NavigateToPose.Goal()
        goal.pose = pose
        self.public_client.send_goal_async(goal)

    def monitor(self):
        if self.active is None or self.downstream is None or self.cancel_sent:
            return
        reason = self.unavailable()
        # The velocity guard stops immediately on an unusable status. Preserve
        # the *active action* briefly during a bounded inter-frame gap only;
        # do not turn one delayed pose into cancellation of the entire route.
        # Lost/rejected poses, map revisions and user cancellation bypass this.
        data = self.localization
        age = data.get("accepted_visual_age_ros_s")
        wall_age = data.get("visual_received_age_wall_s")
        short_gap = (
            reason
            and not self.active.is_cancel_requested
            and time.monotonic() - self.status_wall < 1.0
            and data.get("reason", "").startswith("Aligned;")
            and data.get("stella", {}).get("state") == "Tracking"
            and data.get("stella", {}).get("pose_valid", False)
            and data.get("map_stability", {}).get("ready", False)
            and age is not None
            and 0.5 <= age < 1.5
            and wall_age is not None
            and wall_age < 2.0
        )
        if short_gap:
            if getattr(self, "gap_started", None) is None:
                self.gap_started = time.monotonic()
            if time.monotonic() - self.gap_started < 1.0:
                return
        else:
            self.gap_started = None
        if reason or self.active.is_cancel_requested:
            self.interrupted = bool(reason)
            self.cancel_sent = True
            self.downstream.cancel_goal_async()
            self.announce("Goal stopping: " + (reason or "cancel requested"))

    async def execute(self, handle):
        self.active = handle
        self.gap_started = None
        self.cancel_sent = self.interrupted = False
        result = NavigateToPose.Result()
        try:
            reason = self.unavailable()
            if reason:
                handle.abort()
                result.error_msg = "Localization unavailable: " + reason
                return result
            self.downstream = await self.client.send_goal_async(
                handle.request,
                feedback_callback=lambda msg: (
                    handle.publish_feedback(msg.feedback) if handle.is_active else None
                ),
            )
            if not self.downstream.accepted:
                handle.abort()
                result.error_msg = "Nav2 rejected goal"
                return result
            self.monitor()
            response = await self.downstream.get_result_async()
            result = response.result
            if handle.is_cancel_requested:
                handle.canceled()
            elif (
                response.status == GoalStatus.STATUS_SUCCEEDED
                and not self.interrupted
                and not self.unavailable()
            ):
                handle.succeed()
                self.announce("Goal succeeded")
            else:
                handle.abort()
                if self.interrupted:
                    result.error_msg = "Navigation stopped: localization unavailable"
                if not result.error_msg:
                    result.error_msg = f"Nav2 failed (error_code={result.error_code}); inspect controller/planner diagnostics"
                self.announce("Goal aborted: " + result.error_msg)
            return result
        except Exception as error:
            if handle.is_active:
                handle.abort()
            result.error_msg = str(error)
            self.get_logger().error("Navigation gateway: " + str(error))
            return result
        finally:
            self.active = self.downstream = None
            self.busy = False


def main():
    rclpy.init()
    node = Gateway()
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

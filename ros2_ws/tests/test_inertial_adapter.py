"""ROS message contract checks; run with tools/env.sh sourced (otherwise skipped)."""

import importlib.util
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/robomaster_navigation/scripts"))
ROS = importlib.util.find_spec("rclpy") is not None
if ROS:
    from inertial import Inertial
    from localization_inputs import Inputs
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from wheel_slip import WheelSlipMonitor


class Capture:
    def __init__(self):
        self.values = []

    def publish(self, value):
        self.values.append(value)


@unittest.skipUnless(ROS, "source ros2_ws/tools/env.sh to check ROS message contracts")
class TestInertialAdapter(unittest.TestCase):
    def setUp(self):
        # Callback-only harness: no node, DDS participant, executor or fake measurements in live ROS.
        self.node = Inputs.__new__(Inputs)
        for key, value in dict(
            inertial=Inertial(),
            slip=WheelSlipMonitor(),
            slip_enabled=True,
            last_gyro_stamp=-math.inf,
            last_gyro=0.0,
            last_wheel_status=-math.inf,
            wheel_variance=0.0025,
            wheel_pub=Capture(),
            wheel_status_pub=Capture(),
            wheel_stamp=0.0,
            wheel_stationary=True,
            gyro_variance=0.0004,
            accel_variance=0.04,
            last_status=-math.inf,
            imu_pub=Capture(),
            status_pub=Capture(),
        ).items():
            setattr(self.node, key, value)

    def message(self, t, a=(0, 0, 9.80665)):
        m = Imu()
        m.header.frame_id = "base_link"
        m.header.stamp.sec = int(t)
        m.header.stamp.nanosec = round((t - int(t)) * 1e9)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = a
        return m

    def test_calibrated_acceleration_and_stamp_contract(self):
        for i in range(61):
            t = i * 0.01
            self.node.wheel_stamp = t
            self.node.imu(self.message(t))
        self.node.wheel_stationary = False
        m = self.message(0.61, (0.4, -0.2, 9.80665))
        self.node.imu(m)
        out = self.node.imu_pub.values[-1]
        self.assertEqual(out.header, m.header)
        self.assertAlmostEqual(out.linear_acceleration.x, 0.4)
        self.assertAlmostEqual(out.linear_acceleration.y, -0.2)
        self.assertAlmostEqual(out.linear_acceleration.z, 0)
        self.assertEqual(out.linear_acceleration_covariance[0], 0.04)
        self.assertEqual(out.orientation_covariance[0], -1)

    def test_wheel_slip_reports_fault_without_switching_to_blind_imu(self):
        for i in range(15):
            t = i * 0.034
            self.node.last_gyro_stamp, self.node.last_gyro = t, 0.2
            m = Odometry()
            m.header.stamp.sec = int(t)
            m.header.stamp.nanosec = round((t - int(t)) * 1e9)
            m.twist.twist.linear.x = 0.06
            self.node.wheel(m)
        self.assertTrue(self.node.slip.slipping)
        count = len(self.node.wheel_pub.values)
        self.node.wheel(m)
        self.assertEqual(len(self.node.wheel_pub.values), count + 1)
        # Both inputs continue; navigation must stop on the fault diagnostic.
        self.node.imu(self.message(0.51))
        self.assertEqual(len(self.node.imu_pub.values), 1)
        for i in range(20):
            t = 0.55 + i * 0.034
            self.node.last_gyro_stamp, self.node.last_gyro = t, 0.0
            m = Odometry()
            m.header.stamp.sec = int(t)
            m.header.stamp.nanosec = round((t - int(t)) * 1e9)
            self.node.wheel(m)
        self.assertFalse(self.node.slip.slipping)
        self.assertGreater(len(self.node.wheel_pub.values), count)

    def test_unavailable_and_wrong_frame(self):
        self.node.imu(self.message(0))
        self.assertEqual(self.node.imu_pub.values[-1].linear_acceleration_covariance[0], -1)
        m = self.message(0.01)
        m.header.frame_id = "untransformed_imu"
        self.node.imu(m)
        self.assertEqual(len(self.node.imu_pub.values), 1)

    def test_unavailable_acceleration_preserves_gyro(self):
        m = self.message(0)
        m.linear_acceleration.x = float("nan")
        m.linear_acceleration_covariance[0] = -1
        m.angular_velocity.z = 0.1
        self.node.imu(m)
        out = self.node.imu_pub.values[-1]
        self.assertEqual(out.linear_acceleration_covariance[0], -1)
        self.assertEqual(out.angular_velocity.z, 0.1)
        self.assertFalse(self.node.inertial.ready)

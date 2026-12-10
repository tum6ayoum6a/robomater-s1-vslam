"""Planar complementary heading fusion; odometry yaw is driven by IMU gyro.

This constrains the global navigation pose, not stella's internal bundle adjustment.
"""

import math


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class HeadingFusion:
    def __init__(
        self,
        time_constant=30.0,
        max_correction_rate=math.radians(0.2),
        max_innovation=math.radians(8),
    ):
        if not all(
            math.isfinite(x) and x > 0 for x in (time_constant, max_correction_rate, max_innovation)
        ):
            raise ValueError("Positive finite heading fusion parameters required")
        self.time_constant = time_constant
        self.max_rate = max_correction_rate
        self.max_innovation = max_innovation
        self.offset = None
        self.last_stamp = None
        self.rejected = 0

    def update(self, visual_yaw, imu_odom_yaw, stamp):
        if not all(math.isfinite(x) for x in (visual_yaw, imu_odom_yaw, stamp)):
            raise ValueError("Nonfinite heading input")
        candidate = wrap(visual_yaw - imu_odom_yaw)
        if self.offset is None:
            self.offset, self.last_stamp = candidate, stamp
            return wrap(imu_odom_yaw + self.offset), True, 0.0
        if stamp <= self.last_stamp:
            return wrap(imu_odom_yaw + self.offset), False, wrap(candidate - self.offset)
        dt = min(stamp - self.last_stamp, 0.5)
        self.last_stamp = stamp
        error = wrap(candidate - self.offset)
        if abs(error) > self.max_innovation:
            self.rejected += 1
            return wrap(imu_odom_yaw + self.offset), False, error
        increment = dt / (self.time_constant + dt) * error
        increment = max(-self.max_rate * dt, min(self.max_rate * dt, increment))
        self.offset = wrap(self.offset + increment)
        return wrap(imu_odom_yaw + self.offset), True, error

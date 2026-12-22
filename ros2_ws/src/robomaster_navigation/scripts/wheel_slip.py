"""Wheel/gyro angular consistency monitor, not a contact sensor.

A sustained yaw-rate discrepancy latches wheel velocity rejection until a measured
stop. Straight-line slip is unobservable by this test. Uses sensor timestamps only.
"""

import math


class WheelSlipMonitor:
    def __init__(self, threshold=0.08, confirmation=0.15, release=0.5, max_skew=0.05):
        values = (threshold, confirmation, release, max_skew)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Positive finite slip monitor parameters required")
        self.threshold, self.confirmation, self.release, self.max_skew = values
        self.last_stamp = None
        self.bad_since = self.quiet_since = None
        self.slipping = False
        self.discrepancy = None
        self.events = 0

    def update(self, stamp, vx, vy, wheel_wz, gyro_stamp, gyro_wz):
        if not all(math.isfinite(v) for v in (stamp, vx, vy, wheel_wz, gyro_stamp, gyro_wz)):
            return self.slipping
        if self.last_stamp is not None and stamp < self.last_stamp:
            self.bad_since = self.quiet_since = None
            self.slipping = False
        elif self.last_stamp is not None and stamp == self.last_stamp:
            return self.slipping
        if self.last_stamp is not None and stamp - self.last_stamp > 0.2:
            self.bad_since = self.quiet_since = None
        self.last_stamp = stamp
        if abs(stamp - gyro_stamp) > self.max_skew:
            self.bad_since = self.quiet_since = None
            self.discrepancy = None
            return self.slipping
        self.discrepancy = abs(wheel_wz - gyro_wz)
        if self.discrepancy > self.threshold:
            if self.bad_since is None:
                self.bad_since = stamp
            if stamp - self.bad_since >= self.confirmation and not self.slipping:
                self.slipping = True
                self.events += 1
        else:
            self.bad_since = None
        quiet = math.hypot(vx, vy) < 0.01 and abs(wheel_wz) < 0.015 and abs(gyro_wz) < 0.03
        if quiet:
            if self.quiet_since is None:
                self.quiet_since = stamp
            if stamp - self.quiet_since >= self.release:
                self.slipping = False
        else:
            self.quiet_since = None
        return self.slipping

"""Gyro-propagated gravity direction and stationary bias calibration (SI/FLU).

No simulator orientation, world pose, magnetometer or commanded velocity is used.
The accelerometer cannot observe yaw or distinguish sustained acceleration from tilt.
"""

import numpy as np
from scipy.spatial.transform import Rotation


class Inertial:
    def __init__(self):
        self.gravity = None
        self.bias = np.zeros(3)
        self.samples = []
        self.last_stamp = None
        self.ready = False
        self.stationary_time = 0.0

    def update(self, acceleration, gyro, stamp, stationary):
        a, w = np.asarray(acceleration, float), np.asarray(gyro, float)
        if not np.isfinite(np.r_[a, w, stamp]).all():
            raise ValueError("Nonfinite IMU sample")
        dt = 0.0 if self.last_stamp is None else stamp - self.last_stamp
        if self.last_stamp is not None and dt < 0:
            self.__init__()
            self.last_stamp = stamp
            return None
        if self.last_stamp is not None and dt == 0:
            return None
        self.last_stamp = stamp
        if dt > 0.2:
            self.gravity = None
            self.samples.clear()
            self.ready = False
            self.stationary_time = 0.0
        quiet = stationary and np.linalg.norm(w) < 0.08 and abs(np.linalg.norm(a) - 9.80665) < 0.5
        if not self.ready:
            if quiet:
                self.samples.append((stamp, a.copy(), w.copy()))
                if len(self.samples) >= 40 and stamp - self.samples[0][0] >= 0.5:
                    values = np.array([x[1] for x in self.samples])
                    if np.max(values.std(axis=0)) < 0.08:
                        mean = values.mean(axis=0)
                        self.gravity = mean / np.linalg.norm(mean) * 9.80665
                        self.bias = np.mean([x[2] for x in self.samples], axis=0)
                        self.ready = True
                    self.samples.clear()
            else:
                self.samples.clear()
            return None
        corrected = w - self.bias
        # A vector fixed in world coordinates rotates oppositely in body coordinates.
        self.gravity = Rotation.from_rotvec(-corrected * dt).apply(self.gravity)
        linear = a - self.gravity
        self.stationary_time = (
            self.stationary_time + dt if quiet and np.linalg.norm(linear) < 0.2 else 0.0
        )
        if self.stationary_time > 1.0:
            alpha = dt / (10.0 + dt)
            # Keep the startup gyro bias fixed. A stale wheel "stationary" flag
            # can overlap the start of a slow turn and teach real rotation as bias.
            # Online gyro bias learning needs an independently validated rest detector.
            direction = self.gravity + alpha * (a - self.gravity)
            self.gravity = direction / np.linalg.norm(direction) * 9.80665
            linear = a - self.gravity
        return linear, corrected

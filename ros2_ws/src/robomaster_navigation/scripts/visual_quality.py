"""Reject weak visual geometry and require motion/old-map evidence for recovery."""

import math
from collections import deque

import numpy as np


def yaw(matrix):
    return math.atan2(matrix[1, 0], matrix[0, 0])


def angle(value):
    return math.atan2(math.sin(value), math.cos(value))


class VisualQuality:
    def __init__(self, minimum_inliers=30, minimum_cells=4, max_median_px=2.0):
        self.minimum = minimum_inliers
        self.cells = minimum_cells
        self.max_median = max_median_px
        self.history = deque(maxlen=60)
        self.pending = deque(maxlen=30)
        self.last_stamp = None
        self.ready = False
        self.diagnostics = dict(reason="waiting for visual geometry")

    def reset(self):
        self.history.clear()
        self.pending.clear()
        self.last_stamp = None
        self.ready = False
        self.diagnostics = dict(reason="waiting for visual geometry")

    def geometry(self, tracking, stamp):
        fields = [
            "stamp_ros_s",
            "matched_landmarks",
            "reprojection_inliers",
            "tracked_grid_cells",
            "reprojection_median_px",
        ]
        if tracking.get("state") != "Tracking" or not tracking.get("pose_valid"):
            return "native tracking unavailable"
        if any(k not in tracking for k in fields):
            return "missing native reprojection diagnostics; rebuild stella"
        if tracking.get("reprojection_median_px") is None:
            return "no valid persistent landmark reprojections"
        if not all(
            isinstance(tracking[k], (int, float)) and math.isfinite(tracking[k]) for k in fields
        ):
            return "nonfinite native geometry diagnostic"
        if abs(tracking["stamp_ros_s"] - stamp) > 0.002:
            return "waiting for diagnostics of the same camera frame"
        if tracking["reprojection_inliers"] < self.minimum:
            return "too few persistent reprojection inliers"
        if tracking["reprojection_inliers"] / max(1, tracking["matched_landmarks"]) < 0.5:
            return "reprojection inlier ratio below 0.5"
        if tracking["tracked_grid_cells"] < self.cells:
            return "tracked features cover too little of the image"
        if tracking["reprojection_median_px"] > self.max_median:
            return "median reprojection error too large"
        return ""

    def check(self, tracking, stamp, local, visual):
        reason = self.geometry(tracking, stamp)
        if reason:
            self.ready = False
            self.pending.clear()
            self.diagnostics = dict(reason=reason)
            return False
        if self.last_stamp is not None and stamp <= self.last_stamp:
            self.ready = False
            self.diagnostics = dict(reason="duplicate or reordered visual frame")
            return False
        if self.last_stamp is not None and stamp - self.last_stamp > 1.5:
            self.history.clear()
            self.pending.clear()
        self.last_stamp = stamp
        while self.history and stamp - self.history[0][0] > 1.0:
            self.history.popleft()
        reference = self.history[0] if self.history else (self.pending[0] if self.pending else None)
        if reference is not None:
            t, old_local, old_visual = reference
            a = np.linalg.inv(old_visual) @ visual
            b = np.linalg.inv(old_local) @ local
            translation = float(np.linalg.norm(a[:2, 3] - b[:2, 3]))
            rotation = abs(angle(yaw(a) - yaw(b)))
            dt = min(stamp - t, 1.0)
            if translation > 0.025 + 0.06 * dt or rotation > math.radians(0.5 + dt):
                self.pending.clear()
                self.ready = False
                self.diagnostics = dict(
                    reason="visual motion inconsistent with wheel/IMU",
                    translation_m=translation,
                    yaw_deg=math.degrees(rotation),
                )
                return False
        self.pending.append((stamp, local.copy(), visual.copy()))
        self.ready = len(self.pending) >= 3 and stamp - self.pending[0][0] >= 0.15
        self.diagnostics = dict(
            reason="ready" if self.ready else "confirming consecutive visual poses",
            confirmed_frames=len(self.pending),
            inliers=tracking["reprojection_inliers"],
            median_px=tracking["reprojection_median_px"],
            cells=tracking["tracked_grid_cells"],
        )
        return self.ready

    def commit(self, stamp, local, visual):
        self.history.append((stamp, local.copy(), visual.copy()))


class RecoveryConsensus:
    def __init__(self, min_frames=5, duration=1.2):
        self.min_frames = min_frames
        self.duration = duration
        self.candidates = deque(maxlen=80)
        self.diagnostics = dict(reason="not requested")

    def reset(self):
        self.candidates.clear()
        self.diagnostics = dict(reason="waiting for recovery evidence")

    def consider(
        self,
        stamp,
        visual,
        local,
        *,
        eligible,
        geometry_ok,
        old_matches,
        optimized_ok,
        yaw_innovation,
        translation_innovation,
    ):
        if not eligible or not geometry_ok or old_matches < 15 or not optimized_ok:
            self.candidates.clear()
            self.diagnostics = dict(
                reason="waiting for native recovery, old matches and optimized pose",
                old_matches=old_matches,
            )
            return False
        if yaw_innovation > math.radians(15) or translation_innovation > 2.0:
            self.candidates.clear()
            self.diagnostics = dict(reason="recovery correction outside 2 m / 15 deg bounds")
            return False
        if self.candidates:
            previous = self.candidates[-1]
            if stamp <= previous[0]:
                return False
            prediction = previous[1] @ np.linalg.inv(previous[2]) @ local
            if (
                stamp - previous[0] > 1.0
                or np.linalg.norm(prediction[:2, 3] - visual[:2, 3]) > 0.06
                or abs(angle(yaw(prediction) - yaw(visual))) > math.radians(1.5)
            ):
                self.candidates.clear()
        self.candidates.append((stamp, visual.copy(), local.copy()))
        span = stamp - self.candidates[0][0]
        ready = len(self.candidates) >= self.min_frames and span >= self.duration
        self.diagnostics = dict(
            reason="verified" if ready else "confirming recovery",
            frames=len(self.candidates),
            span_s=span,
            old_matches=old_matches,
        )
        return ready

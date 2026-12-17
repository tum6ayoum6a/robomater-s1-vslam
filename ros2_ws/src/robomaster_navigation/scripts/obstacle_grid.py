#!/usr/bin/env python3
"""Conservative grid mathematics: absence of landmarks is never free space."""

import math

import numpy as np
from scipy.spatial import cKDTree


class ObstacleGrid:
    def __init__(self, size=20.0, resolution=0.05):
        self.resolution = resolution
        self.n = int(round(size / resolution))
        self.origin = -self.n * resolution / 2
        self.free = np.zeros((self.n, self.n), dtype=bool)
        self.camera_votes = np.zeros_like(self.free, dtype=np.uint8)
        self.camera_last_xy = np.full((self.n, self.n, 2), np.nan, dtype=np.float32)
        self.tof = np.zeros_like(self.free)
        self.visual = np.zeros_like(self.free)
        self.yy, self.xx = np.mgrid[: self.n, : self.n]
        self.x = self.origin + (self.xx + 0.5) * resolution
        self.y = self.origin + (self.yy + 0.5) * resolution

    def footprint(self, x, y, yaw):
        # Restrict work to the robot bounding box, not the full 400x400 map at odom rate.
        ix = int((x - self.origin) / self.resolution)
        iy = int((y - self.origin) / self.resolution)
        span = int(math.ceil(0.27 / self.resolution)) + 1
        xs = slice(max(0, ix - span), min(self.n, ix + span + 1))
        ys = slice(max(0, iy - span), min(self.n, iy + span + 1))
        if xs.start >= xs.stop or ys.start >= ys.stop:
            return
        dx, dy = self.x[ys, xs] - x, self.y[ys, xs] - y
        c, s = math.cos(yaw), math.sin(yaw)
        self.free[ys, xs] |= (np.abs(c * dx + s * dy) <= 0.20) & (np.abs(-s * dx + c * dy) <= 0.17)

    def range_arc(self, x, y, yaw, distance, fov):
        if not math.isfinite(distance) or distance <= 0:
            return
        dx, dy = self.x - x, self.y - y
        angle = np.arctan2(np.sin(np.arctan2(dy, dx) - yaw), np.cos(np.arctan2(dy, dx) - yaw))
        # A scalar cannot tell which direction returned the echo. Block the entire arc.
        self.tof |= (np.abs(np.hypot(dx, dy) - distance) <= self.resolution) & (
            np.abs(angle) <= fov / 2
        )

    def landmarks(self, points, floor_z):
        self.visual[:] = False  # replace, not accumulate: loop closure moves points
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        points = points[(points[:, 2] > floor_z + 0.08) & (points[:, 2] < floor_z + 0.65)]
        if len(points):
            # Metric outlier filter: at least two OTHER neighbours within 15 cm.
            counts = cKDTree(points).query_ball_point(points, 0.15, return_length=True)
            points = points[counts >= 3]
            cells = np.floor((points[:, :2] - self.origin) / self.resolution).astype(int)
            cells = cells[((cells >= 0) & (cells < self.n)).all(axis=1)]
            self.visual[cells[:, 1], cells[:, 0]] = True

    def camera_observation(self, yy, xx, floor, camera_xy, baseline=0.05, blocked=None):
        # A repeated inference at the same pose does not corroborate free space.
        if not len(yy):
            return
        reject = np.zeros_like(floor) if blocked is None else np.asarray(blocked, dtype=bool)
        floor = np.asarray(floor, dtype=bool) & ~reject
        self.camera_votes[yy[reject], xx[reject]] = 0
        self.camera_last_xy[yy[reject], xx[reject]] = np.nan
        y, x = yy[floor], xx[floor]
        previous = self.camera_last_xy[y, x]
        independent = ~np.isfinite(previous).all(axis=1) | (
            np.linalg.norm(previous - camera_xy, axis=1) >= baseline
        )
        y, x = y[independent], x[independent]
        self.camera_votes[y, x] = np.minimum(self.camera_votes[y, x] + 1, 3)
        self.camera_last_xy[y, x] = camera_xy

    def source_counts(self):
        occupied = self.tof | self.visual
        return {
            "occupied_total": int(occupied.sum()),
            "occupied_tof": int(self.tof.sum()),
            "occupied_visual": int(self.visual.sum()),
            "occupied_tof_only": int((self.tof & ~self.visual).sum()),
            "occupied_visual_only": int((self.visual & ~self.tof).sum()),
            "occupied_overlap": int((self.tof & self.visual).sum()),
            "camera_confirmed_cells": int((self.camera_votes >= 2).sum()),
        }

    def data(self):
        result = np.full((self.n, self.n), -1, dtype=np.int8)
        result[self.free | (self.camera_votes >= 2)] = 0
        result[self.tof | self.visual] = 100
        return result

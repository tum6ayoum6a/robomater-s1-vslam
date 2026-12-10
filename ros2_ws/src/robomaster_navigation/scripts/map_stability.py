"""Detect revisions of already mapped landmarks without moving or freezing points."""

import math

import numpy as np


class MapStability:
    def __init__(self, max_median_shift=0.05, max_yaw_deg=1.0, required_stable=3, min_common=30):
        self.max_shift = max_median_shift
        self.max_yaw = math.radians(max_yaw_deg)
        self.required = required_stable
        self.minimum = min_common
        self.previous = None
        self.anchor = None
        self.stable = 0
        self.ready = False
        self.details = {"reason": "waiting for landmark IDs"}

    def observe(self, ids, xyz, observations):
        ids, xyz, observations = np.asarray(ids), np.asarray(xyz), np.asarray(observations)
        keep = (observations >= 5) & np.isfinite(xyz).all(axis=1)
        current = (ids[keep].copy(), xyz[keep].copy())
        changed = False
        details = {"common_ids": 0, "median_shift_m": None, "rigid_yaw_deg": None}
        reference = self.anchor if self.ready and self.anchor is not None else self.previous
        was_ready = self.ready
        if reference is not None:
            _, ia, ib = np.intersect1d(reference[0], current[0], return_indices=True)
            details["common_ids"] = len(ia)
            if len(ia) >= self.minimum:
                a, b = reference[1][ia], current[1][ib]
                delta = b - a
                median = float(np.median(np.linalg.norm(delta, axis=1)))
                residual = np.linalg.norm(delta - np.median(delta, axis=0), axis=1)
                med = float(np.median(residual))
                mad = float(np.median(np.abs(residual - med)))
                inliers = residual <= max(0.03, med + 3 * 1.4826 * mad)
                angle = 0.0
                if inliers.sum() >= self.minimum:
                    x, y = a[inliers, :2], b[inliers, :2]
                    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
                    if np.linalg.svd(x, compute_uv=False)[1] > 0.01:
                        u, _, vt = np.linalg.svd(x.T @ y)
                        rot = vt.T @ np.diag([1.0, np.linalg.det(vt.T @ u.T)]) @ u.T
                        angle = math.atan2(rot[1, 0], rot[0, 0])
                changed = median > self.max_shift or abs(angle) > self.max_yaw
                self.stable = 0 if changed else self.stable + 1
                details.update(median_shift_m=median, rigid_yaw_deg=math.degrees(angle))
            else:
                changed = self.ready
                self.stable = 0
        self.previous = current
        self.ready = self.stable >= self.required
        if changed:
            self.anchor = None
        elif self.ready and not was_ready:
            self.anchor = current
        details.update(
            ready=self.ready,
            stable_snapshots=self.stable,
            reason="landmark geometry revised"
            if changed
            else ("stable" if self.ready else "waiting for stable landmark geometry"),
        )
        self.details = details
        return changed

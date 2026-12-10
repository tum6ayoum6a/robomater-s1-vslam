"""Recover a changed visual-map gauge using the same persistent landmark IDs.

Never accepts a camera jump just because odometry disagrees. A candidate needs a
large consensus of old mapped landmarks, and still passes pose/IMU gates later.
"""

import math

import numpy as np
from similarity import fit_similarity


class MapAnchors:
    def __init__(self, min_common=50, max_rmse=0.02):
        self.minimum = min_common
        self.max_rmse = max_rmse
        self.ids = None
        self.xyz = None
        self.diagnostics = {"state": "waiting for stable landmark anchors"}

    def reference(self, ids, metric_points, observations):
        keep = (np.asarray(observations) >= 3) & np.isfinite(metric_points).all(axis=1)
        indices = np.flatnonzero(keep)
        if len(indices) < self.minimum:
            return False
        indices = indices[np.argsort(np.asarray(observations)[indices])[-2000:]]
        self.ids = np.asarray(ids)[indices].copy()
        self.xyz = np.asarray(metric_points)[indices].copy()
        self.diagnostics = {"state": "anchored", "anchors": len(indices)}
        return True

    def common_count(self, ids):
        return 0 if self.ids is None else len(np.intersect1d(self.ids, ids))

    def propose(self, ids, raw_points, observations, solution):
        if self.ids is None:
            return None
        keep = (np.asarray(observations) >= 3) & np.isfinite(raw_points).all(axis=1)
        ids, raw_points = np.asarray(ids)[keep], np.asarray(raw_points)[keep]
        _, old, new = np.intersect1d(self.ids, ids, return_indices=True)
        self.diagnostics = {"state": "checking", "common_ids": len(old)}
        if len(old) < self.minimum:
            self.diagnostics["state"] = "not enough common anchors"
            return None
        source, target = raw_points[new], self.xyz[old]
        s, r, t, _, _ = solution
        shift = float(np.median(np.linalg.norm(s * source @ r.T + t - target, axis=1)))
        if shift < 0.08:
            self.diagnostics.update(state="anchors consistent", median_shift_m=shift)
            return None
        try:
            candidate = fit_similarity(source, target, min_baseline=0.4, max_rmse=self.max_rmse)
        except ValueError as error:
            self.diagnostics.update(state="rejected", reason=str(error), median_shift_m=shift)
            return None
        ns, nr, nt, rmse, inliers = candidate
        ratio = ns / s
        if inliers < self.minimum or not 0.5 < ratio < 2.0:
            self.diagnostics.update(state="rejected", reason="anchor inliers or scale ratio")
            return None
        angle = math.acos(float(np.clip((np.trace(nr @ r.T) - 1) / 2, -1, 1)))
        self.diagnostics.update(
            state="rebase accepted",
            median_shift_m=shift,
            rmse_m=rmse,
            inliers=inliers,
            scale_ratio=ratio,
            rotation_change_deg=math.degrees(angle),
        )
        return candidate


def visual_camera_prior(solution, correction, local_base, base_camera):
    scale, rotation, translation, _, _ = solution
    metric = correction @ local_base @ base_camera
    visual = np.eye(4)
    visual[:3, :3] = rotation.T @ metric[:3, :3]
    visual[:3, 3] = rotation.T @ (metric[:3, 3] - translation) / scale
    return visual

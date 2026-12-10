"""Metric display/obstacle cloud selection; original landmarks remain available."""

import numpy as np
from scipy.spatial import cKDTree


def select_metric(points, observations, min_observations=3, radius=0.15, min_neighbors=3):
    xyz = np.asarray(points, dtype=float)
    keep = np.isfinite(xyz).all(axis=1) & (np.asarray(observations) >= min_observations)
    indices = np.flatnonzero(keep)
    if radius > 0 and len(indices):
        count = cKDTree(xyz[indices]).query_ball_point(xyz[indices], radius, return_length=True) - 1
        keep[indices] = count >= min_neighbors
    return keep

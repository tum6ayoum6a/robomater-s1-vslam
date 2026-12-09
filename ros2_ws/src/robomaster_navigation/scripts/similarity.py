"""Robust, non-reflecting Sim(3) fit; no ROS or ground-truth dependencies."""

import numpy as np


def _fit(source, target):
    a, b = source.mean(axis=0), target.mean(axis=0)
    x, y = source - a, target - b
    u, values, vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(sign) @ vt
    variance = np.mean(np.sum(x * x, axis=1))
    if variance < 1e-10:
        raise ValueError("No visual translation")
    scale = float(values @ sign / variance)
    return scale, rotation, b - scale * rotation @ a


def fit_similarity(source, target, min_baseline=0.6, max_rmse=0.12):
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 20:
        raise ValueError("Need >=20 synchronized 3D correspondences")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite correspondences")
    singular = np.linalg.svd(target - target.mean(axis=0), compute_uv=False)
    if (
        np.linalg.norm(np.ptp(target, axis=0)) < min_baseline
        or singular[1] < 0.15
        or singular[1] / max(singular[0], 1e-9) < 0.2
    ):
        raise ValueError(
            "Need translation in two directions; rotate-only/straight paths are insufficient"
        )
    keep = np.ones(len(source), dtype=bool)
    for _ in range(4):
        if keep.sum() < 20:
            raise ValueError("Not enough inliers")
        scale, rotation, translation = _fit(source[keep], target[keep])
        error = np.linalg.norm(scale * source @ rotation.T + translation - target, axis=1)
        median = np.median(error[keep])
        mad = np.median(np.abs(error[keep] - median))
        keep = error <= max(0.04, median + 3 * 1.4826 * mad)
    if keep.sum() < max(20, int(0.7 * len(source))):
        raise ValueError("Too many rejected correspondences")
    scale, rotation, translation = _fit(source[keep], target[keep])
    rmse = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (scale * source[keep] @ rotation.T + translation - target[keep]) ** 2, axis=1
                )
            )
        )
    )
    if not 0.02 < scale < 50 or rmse > max_rmse:
        raise ValueError("Similarity scale/residual outside bounds")
    return scale, rotation, translation, rmse, int(keep.sum())

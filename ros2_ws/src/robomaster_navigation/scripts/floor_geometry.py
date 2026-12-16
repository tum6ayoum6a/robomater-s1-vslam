"""Camera-only floor evidence: metric depth fit + known flat-floor geometry.

No color thresholds, scene labels, virtual scan or simulator ground truth.
"""

import math

import numpy as np
from scipy.ndimage import binary_erosion


def visible_floor_landmarks(
    points,
    camera_transform,
    k,
    shape,
    floor_z,
    tolerance=0.04,
    diagnostics=None,
    visibility_mask=None,
):
    """Select floor anchors after a sparse all-surface z-buffer, not before it.

    Relative-depth models have local surface bias: a wall-dominated fit need not
    describe the floor. The local fit still needs measured, metric SLAM anchors.
    """
    xyz = np.asarray(points, dtype=float).reshape(-1, 3)
    if diagnostics is None:
        diagnostics = {}
    diagnostics["input_points"] = len(xyz)
    camera = (xyz - camera_transform[:3, 3]) @ camera_transform[:3, :3]
    good = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0.2) & (camera[:, 2] < 6.0)
    xyz, camera = xyz[good], camera[good]
    diagnostics["in_depth_range"] = len(xyz)
    h, w = shape
    u = np.rint(k[0, 0] * camera[:, 0] / camera[:, 2] + k[0, 2]).astype(int)
    v = np.rint(k[1, 1] * camera[:, 1] / camera[:, 2] + k[1, 2]).astype(int)
    good = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    xyz, camera, u, v = xyz[good], camera[good], u[good], v[good]
    diagnostics["in_image"] = len(xyz)
    if visibility_mask is not None:
        keep = visibility_mask[v, u] > 0
        xyz, camera, u, v = xyz[keep], camera[keep], u[keep], v[keep]
    diagnostics["unmasked"] = len(xyz)
    diagnostics["near_floor_in_image"] = int((np.abs(xyz[:, 2] - floor_z) <= tolerance).sum())
    diagnostics["nearest_floor_height_error_m"] = (
        float(np.min(np.abs(xyz[:, 2] - floor_z))) if len(xyz) else None
    )
    bins = (v // 8) * (w // 8 + 1) + u // 8
    order = np.argsort(camera[:, 2])
    _, unique = np.unique(bins[order], return_index=True)
    indices = order[unique]
    diagnostics["visible_surface_patches"] = len(indices)
    indices = indices[np.abs(xyz[indices, 2] - floor_z) <= tolerance]
    diagnostics["visible_floor_patches"] = len(indices)
    return camera[indices]


def propagate_visual_pose(raw_base, local_then, local_now, delta_s):
    """Project a measured visual body pose to a nearby RGB timestamp using local motion.

    The original visual timestamp remains intact; this is bounded interpolation/
    propagation for projection, not a new camera localization measurement.
    """
    if not math.isfinite(delta_s) or abs(delta_s) > 0.25:
        raise ValueError("no visual pose within 250 ms for motion compensation")
    relative = np.linalg.inv(local_then) @ local_now
    angle = math.acos(float(np.clip((np.trace(relative[:3, :3]) - 1) / 2, -1, 1)))
    if not np.isfinite(relative).all() or np.linalg.norm(relative[:3, 3]) > 0.2 or angle > 0.25:
        raise ValueError("local motion too large for camera synchronization")
    return raw_base @ relative


def fit_inverse_depth(relative, camera_points, k, min_points=25):
    h, w = relative.shape
    p = np.asarray(camera_points, dtype=float).reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > 0.2) & (p[:, 2] < 6.0)]
    if not len(p):
        raise ValueError("no projected landmarks")
    u = np.rint(k[0, 0] * p[:, 0] / p[:, 2] + k[0, 2]).astype(int)
    v = np.rint(k[1, 1] * p[:, 1] / p[:, 2] + k[1, 2]).astype(int)
    keep = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, p = u[keep], v[keep], p[keep]
    # Multiple mapped surfaces may project to the same image patch; retain nearest.
    bins = (v // 8) * (w // 8 + 1) + u // 8
    order = np.argsort(p[:, 2])
    _, unique = np.unique(bins[order], return_index=True)
    indices = order[unique]
    u, v, p = u[indices], v[indices], p[indices]
    q = relative[v, u].astype(float)
    z = p[:, 2]
    good = np.isfinite(q)
    q, z, u, v = q[good], z[good], u[good], v[good]
    if len(q) < min_points:
        raise ValueError("not enough visible landmark patches")
    if np.ptp(np.percentile(z, [10, 90])) < 0.4:
        raise ValueError("landmark depth baseline too small")
    coverage = np.unique((v * 4 // h) * 4 + u * 4 // w).size
    if coverage < 4:
        raise ValueError("landmarks concentrated in too few image regions")
    center = float(np.median(q))
    spread = float(np.percentile(q, 90) - np.percentile(q, 10))
    if spread < 1e-5:
        raise ValueError("relative depth lacks variation")
    x = (q - center) / spread
    y = 1 / z
    rng = np.random.default_rng(42)
    best = None
    for _ in range(160):
        i, j = rng.choice(len(x), 2, replace=False)
        if abs(x[i] - x[j]) < 0.1:
            continue
        a = (y[i] - y[j]) / (x[i] - x[j])
        b = y[i] - a * x[i]
        if a <= 0:
            continue
        inv = a * x + b
        predicted = np.divide(1.0, inv, out=np.full_like(inv, np.inf), where=inv > 1e-6)
        inliers = np.abs(predicted - z) < (0.08 + 0.08 * z)
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < max(min_points, int(0.55 * len(x))):
        raise ValueError("depth/SLAM consensus insufficient")
    for _ in range(3):
        a, b = np.linalg.lstsq(
            np.column_stack([x[best], np.ones(best.sum())]), y[best], rcond=None
        )[0]
        inv = a * x + b
        predicted = np.divide(1.0, inv, out=np.full_like(inv, np.inf), where=inv > 1e-6)
        best = np.abs(predicted - z) < (0.08 + 0.08 * z)
    if a <= 0 or best.sum() < max(min_points, int(0.55 * len(x))):
        raise ValueError("invalid inverse-depth fit")
    rmse = float(np.sqrt(np.mean((predicted[best] - z[best]) ** 2)))
    relative_error = float(np.median(np.abs(predicted[best] - z[best]) / z[best]))
    if rmse > 0.15 or relative_error > 0.08:
        raise ValueError("metric depth residual too high")
    return {
        "a": float(a / spread),
        "b": float(b - a * center / spread),
        "inliers": int(best.sum()),
        "candidates": len(x),
        "rmse_m": rmse,
        "relative_error": relative_error,
        "image_regions": int(coverage),
    }


def floor_plane_depth(camera_points, camera_transform, floor_z):
    """Denoise already-selected floor anchors along their original image rays.

    A 4 cm landmark height error at a low camera can cause tens of centimetres
    of depth error. Intersecting its ray with the assumed flat ground avoids
    fitting that triangulation noise into the dense model. This does not select
    any new pixels and cannot turn a wall-only map into floor evidence.
    """
    points = np.asarray(camera_points, dtype=float).reshape(-1, 3)
    rays = points / points[:, 2:3]
    vertical = (rays @ camera_transform[:3, :3].T)[:, 2]
    depth = np.divide(
        floor_z - camera_transform[2, 3],
        vertical,
        out=np.full(len(points), np.nan),
        where=np.abs(vertical) > 1e-6,
    )
    keep = np.isfinite(depth) & (depth > 0.2) & (depth < 6.0)
    return rays[keep] * depth[keep, None]


def floor_mask(
    relative,
    fit,
    k,
    camera_transform,
    floor_z,
    barrel_mask=None,
    max_height_error=0.035,
    max_normal_deg=15.0,
    max_range=2.0,
    stride=4,
):
    h, w = relative.shape
    q = relative[::stride, ::stride].astype(float)
    vv, uu = np.mgrid[0:h:stride, 0:w:stride]
    rays = np.stack([(uu - k[0, 2]) / k[0, 0], (vv - k[1, 2]) / k[1, 1], np.ones_like(q)], axis=-1)
    inv = fit["a"] * q + fit["b"]
    depth = np.divide(1.0, inv, out=np.full_like(inv, np.nan), where=inv > 1e-6)
    camera = rays * depth[..., None]
    world = camera @ camera_transform[:3, :3].T + camera_transform[:3, 3]
    du = np.gradient(world, axis=1)
    dv = np.gradient(world, axis=0)
    normal = np.cross(du, dv)
    norm = np.linalg.norm(normal, axis=-1)
    vertical = np.divide(np.abs(normal[..., 2]), norm, out=np.zeros_like(norm), where=norm > 1e-9)
    range_xy = np.linalg.norm(world[..., :2] - camera_transform[:2, 3], axis=-1)
    mask = (
        np.isfinite(world).all(axis=-1)
        & (depth > 0.15)
        & (depth < 6.0)
        & (np.abs(world[..., 2] - floor_z) < max_height_error)
        & (vertical > math.cos(math.radians(max_normal_deg)))
        & (range_xy < max_range)
    )
    if barrel_mask is not None:
        mask &= barrel_mask[::stride, ::stride] > 0
    mask = binary_erosion(mask, iterations=2, border_value=0)
    return np.repeat(np.repeat(mask, stride, axis=0), stride, axis=1)[:h, :w]


def projected_floor_cells(
    grid,
    mask,
    k,
    camera_transform,
    floor_z,
    base_xy,
    max_range=2.0,
    visibility_mask=None,
    obstruction=None,
):
    """Project each cell and all four corners; do not fill gaps by ray clearing."""
    h, w = mask.shape
    ix = int((base_xy[0] - grid.origin) / grid.resolution)
    iy = int((base_xy[1] - grid.origin) / grid.resolution)
    span = int(math.ceil(max_range / grid.resolution)) + 2
    xs = slice(max(0, ix - span), min(grid.n, ix + span + 1))
    ys = slice(max(0, iy - span), min(grid.n, iy + span + 1))
    if xs.start >= xs.stop or ys.start >= ys.stop:
        return np.array([], int), np.array([], int), np.array([], bool), np.array([], bool)
    gx, gy = grid.x[ys, xs].ravel(), grid.y[ys, xs].ravel()
    within = np.hypot(gx - base_xy[0], gy - base_xy[1]) <= max_range
    viewed = within.copy()
    free = within.copy()
    blocked = np.zeros_like(within)
    for dx, dy in [(0, 0), (-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5)]:
        points = np.column_stack(
            [gx + dx * grid.resolution, gy + dy * grid.resolution, np.full_like(gx, floor_z)]
        )
        camera = (points - camera_transform[:3, 3]) @ camera_transform[:3, :3]
        z = camera[:, 2]
        valid = z > 0.05
        u = np.rint(k[0, 0] * camera[:, 0] / np.maximum(z, 0.001) + k[0, 2]).astype(int)
        v = np.rint(k[1, 1] * camera[:, 1] / np.maximum(z, 0.001) + k[1, 2]).astype(int)
        valid &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if visibility_mask is not None:
            visible = np.zeros_like(valid)
            visible[valid] = visibility_mask[v[valid], u[valid]] > 0
            valid &= visible
        evidence = np.zeros_like(valid)
        evidence[valid] = mask[v[valid], u[valid]]
        if obstruction is not None:
            obstruction_evidence = np.zeros_like(valid)
            obstruction_evidence[valid] = obstruction[v[valid], u[valid]]
            blocked |= valid & obstruction_evidence
        viewed &= valid
        free &= valid & evidence
    yy, xx = np.mgrid[ys, xs]
    observed = viewed | (within & blocked)
    return yy.ravel()[observed], xx.ravel()[observed], free[observed], blocked[observed]


def obstruction_mask(relative, fit, k, camera_transform, floor_z, barrel_mask=None, stride=4):
    """Positive foreground obstruction; an uncertain floor pixel is not negative evidence."""
    h, w = relative.shape
    q = relative[::stride, ::stride].astype(float)
    vv, uu = np.mgrid[0:h:stride, 0:w:stride]
    rays = np.stack([(uu - k[0, 2]) / k[0, 0], (vv - k[1, 2]) / k[1, 1], np.ones_like(q)], axis=-1)
    inv = fit["a"] * q + fit["b"]
    depth = np.divide(1.0, inv, out=np.full_like(inv, np.nan), where=inv > 1e-6)
    direction = rays @ camera_transform[:3, :3].T
    vertical = direction[..., 2]
    ground_depth = np.divide(
        floor_z - camera_transform[2, 3],
        vertical,
        out=np.full_like(vertical, np.nan),
        where=vertical < -1e-6,
    )
    height = camera_transform[2, 3] + vertical * depth
    mask = (
        np.isfinite(depth)
        & (depth > 0.15)
        & (depth < 6.0)
        & (height > floor_z + 0.08)
        & (depth < ground_depth - 0.10)
    )
    if barrel_mask is not None:
        mask &= barrel_mask[::stride, ::stride] > 0
    return np.repeat(np.repeat(mask, stride, axis=0), stride, axis=1)[:h, :w]

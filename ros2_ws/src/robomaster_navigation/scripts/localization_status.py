"""UI state selection for metric localization; no implied metric conversion before calibration."""


def status_stage(rgb, odometry, visual, aligned, usable, metric_points):
    if rgb == 0:
        return "waiting_camera", "No RGB frames received"
    if odometry == 0:
        return "waiting_odometry", "No wheel/IMU EKF odometry received"
    if visual == 0:
        return (
            "waiting_visual_initialization",
            "stella has no camera pose yet; translate while viewing textured surfaces",
        )
    if not aligned:
        return "calibrating_scale", "Drive backward and sideways; keep turret centered"
    if not usable:
        return "visual_unavailable", "Visual correction is stale or rejected; check reason"
    if metric_points == 0:
        return "waiting_confirmed_landmarks", "Waiting for landmarks observed in >=3 keyframes"
    return "ready", "Metric cloud ready (wheel-anchored scale)"

"""Small, native asyncio client for RoboMaster EP, Python 3.12+."""

from .errors import (
    ActionFailed,
    CommandRejected,
    CommandTimeout,
    ConnectionClosed,
    ProtocolError,
    RoboMasterError,
)
from .robot import ActionResult, ConnectionConfig, Mode, Robot, Subscription
from .telemetry import Attitude, Battery, Esc, GimbalAngles, Imu, Position, TelemetrySample, Topic
from .video import H264Chunk, VideoFrame

__version__ = "0.1.0"
__all__ = [
    "ActionFailed",
    "ActionResult",
    "Attitude",
    "Battery",
    "CommandRejected",
    "CommandTimeout",
    "ConnectionClosed",
    "ConnectionConfig",
    "Esc",
    "GimbalAngles",
    "H264Chunk",
    "Imu",
    "Mode",
    "Position",
    "ProtocolError",
    "RoboMasterError",
    "Robot",
    "Subscription",
    "TelemetrySample",
    "Topic",
    "VideoFrame",
]

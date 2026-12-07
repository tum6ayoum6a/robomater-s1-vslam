"""Telemetry payloads and units. IMU floats are preserved in DJI wire units."""

import struct
import time
from dataclasses import dataclass
from enum import StrEnum

from .errors import ProtocolError


class Topic(StrEnum):
    IMU = "imu"
    ATTITUDE = "attitude"
    POSITION = "position"
    GIMBAL = "gimbal"
    ESC = "esc"
    BATTERY = "battery"


UIDS = {
    Topic.BATTERY: 0x000200096862229F,
    Topic.IMU: 0x00020009A7985B8D,
    Topic.ATTITUDE: 0x000200096B986306,
    Topic.POSITION: 0x00020009EEB7CECE,
    Topic.GIMBAL: 0x00020009F79B3C97,
    Topic.ESC: 0x00020009C14CB7C5,
}


@dataclass(frozen=True, slots=True)
class Battery:
    percent: int


@dataclass(frozen=True, slots=True)
class Imu:
    acc_x: float
    acc_y: float
    acc_z: float
    gyro_x: float
    gyro_y: float
    gyro_z: float


@dataclass(frozen=True, slots=True)
class Attitude:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


@dataclass(frozen=True, slots=True)
class Position:
    x_m: float
    y_m: float
    z_raw: float
    # DJI docs call z a rotation, but SDK decodes three float32 values and scales z / 10.
    # Preserve the wire value pending hardware verification; never label it altitude.


@dataclass(frozen=True, slots=True)
class GimbalAngles:
    pitch_deg: float
    yaw_deg: float
    pitch_ground_deg: float
    yaw_ground_deg: float
    status: int


@dataclass(frozen=True, slots=True)
class Esc:
    speed_rpm: tuple[int, ...]
    angle_raw: tuple[int, ...]
    counters: tuple[int, ...]
    state: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TelemetrySample:
    topic: Topic
    received_monotonic_ns: int
    received_unix_ns: int
    sequence: int
    data: Imu | Attitude | Position | GimbalAngles | Esc | Battery
    raw_payload: bytes


def decode(topic: Topic, payload: bytes, sequence: int) -> TelemetrySample:
    """Timestamp at host dispatch, not at sensor acquisition. No implicit IMU SI conversion."""
    mono, wall = time.monotonic_ns(), time.time_ns()
    try:
        match topic:
            case Topic.BATTERY:
                _, _, _, percent, _ = struct.unpack("<HhiBB", payload)
                data = Battery(percent)
            case Topic.IMU:
                data = Imu(*struct.unpack("<6f", payload))
            case Topic.ATTITUDE:
                data = Attitude(*struct.unpack("<3f", payload))
            case Topic.POSITION:
                data = Position(*struct.unpack("<3f", payload))
            case Topic.GIMBAL:
                yg, pg, y, p, status = struct.unpack("<hhhhB", payload)
                data = GimbalAngles(p / 10, y / 10, pg / 10, yg / 10, status)
            case Topic.ESC:
                fields = struct.unpack("<8h4I4B", payload)
                data = Esc(fields[:4], fields[4:8], fields[8:12], fields[12:16])
    except struct.error as exc:
        raise ProtocolError(f"Invalid {topic} payload length={len(payload)}") from exc
    return TelemetrySample(topic, mono, wall, sequence, data, payload)

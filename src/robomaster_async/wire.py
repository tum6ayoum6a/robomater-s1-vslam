"""DJI V1 framing. Derived from DJI RoboMaster-SDK protocol.py/algo.py (Apache-2.0).

Only framing lives here; no sockets, global sequence counters or SDK dependency.
"""

import struct
from dataclasses import dataclass

from .errors import ProtocolError

SDK_HOST = 9 + 6 * 32
ROBOT_HOST = 9
CHASSIS_HOST = 3 + 6 * 32
GIMBAL_HOST = 4
CAMERA_HOST = 1


def _crc(data: bytes, initial: int, polynomial: int) -> int:
    value = initial
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ (polynomial if value & 1 else 0)
    return value


def crc8(data: bytes) -> int:
    return _crc(data, 0x77, 0x8C)


def crc16(data: bytes) -> int:
    return _crc(data, 0x3692, 0x8408)


@dataclass(frozen=True, slots=True)
class Packet:
    sender: int
    receiver: int
    sequence: int
    cmdset: int
    cmdid: int
    payload: bytes = b""
    is_ack: bool = False
    need_ack: int = 2

    def pack(self) -> bytes:
        length = 13 + len(self.payload)
        if length > 1023:
            raise ValueError("V1 packet exceeds 1023 bytes")
        header = bytes((0x55, length & 255, 4 | (length >> 8)))
        body = header + bytes((crc8(header), self.sender, self.receiver))
        body += struct.pack(
            "<HBBB",
            self.sequence,
            (int(self.is_ack) << 7) | (self.need_ack << 5),
            self.cmdset,
            self.cmdid,
        )
        body += self.payload
        return body + struct.pack("<H", crc16(body))


def unpack(data: bytes) -> Packet:
    if len(data) < 13 or data[0] != 0x55:
        raise ProtocolError("Missing V1 header or truncated packet")
    length = data[1] | ((data[2] & 3) << 8)
    if data[2] & 0xFC != 4 or length != len(data):
        raise ProtocolError("Invalid V1 version/length")
    if crc8(data[:3]) != data[3] or crc16(data[:-2]) != int.from_bytes(data[-2:], "little"):
        raise ProtocolError("CRC mismatch")
    return Packet(
        data[4],
        data[5],
        int.from_bytes(data[6:8], "little"),
        data[9],
        data[10],
        data[11:-2],
        bool(data[8] & 128),
        (data[8] >> 5) & 3,
    )


def unpack_datagram(data: bytes) -> list[Packet]:
    """A datagram can contain several complete V1 frames; never join unrelated datagrams."""
    packets = []
    while data:
        if len(data) < 4:
            raise ProtocolError("Truncated datagram")
        length = data[1] | ((data[2] & 3) << 8)
        if length < 13 or length > len(data):
            raise ProtocolError("Invalid datagram frame length")
        packets.append(unpack(data[:length]))
        data = data[length:]
    return packets

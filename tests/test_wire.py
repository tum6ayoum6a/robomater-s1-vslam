import json
import struct
import unittest
from pathlib import Path

from robomaster_async.errors import ProtocolError
from robomaster_async.telemetry import Topic, decode
from robomaster_async.wire import Packet, unpack, unpack_datagram


class WireTests(unittest.TestCase):
    def test_official_sdk_golden_packets(self):
        fixtures = json.loads(Path(__file__).with_name("golden_packets.json").read_text())
        for fixture in fixtures:
            with self.subTest(fixture["name"]):
                packet = Packet(
                    201,
                    fixture["target"],
                    10001,
                    fixture["cmdset"],
                    fixture["cmdid"],
                    bytes.fromhex(fixture["payload"]),
                    need_ack=fixture["need_ack"],
                )
                self.assertEqual(packet.pack().hex(), fixture["packet"])
                self.assertEqual(unpack(packet.pack()), packet)

    def test_crc_and_truncation_are_rejected(self):
        data = Packet(201, 9, 10001, 63, 0xD1, b"\x01").pack()
        for index in (0, 3, 8, 11, len(data) - 1):
            damaged = bytearray(data)
            damaged[index] ^= 1
            with self.assertRaises(ProtocolError):
                unpack(bytes(damaged))
        with self.assertRaises(ProtocolError):
            unpack(data[:-1])
        self.assertEqual(len(unpack_datagram(data + data)), 2)

    def test_gimbal_angle_order_and_scale(self):
        sample = decode(Topic.GIMBAL, struct.pack("<hhhhB", 100, 200, 300, 400, 4), 1)
        self.assertEqual(sample.data.pitch_deg, 40)
        self.assertEqual(sample.data.yaw_deg, 30)
        self.assertEqual(sample.data.pitch_ground_deg, 20)
        self.assertEqual(sample.data.yaw_ground_deg, 10)

    def test_position_preserves_ambiguous_z(self):
        sample = decode(Topic.POSITION, struct.pack("<fff", 1, 2, 300), 1)
        self.assertEqual(sample.data.z_raw, 300)

    def test_battery_and_esc_payloads(self):
        sample = decode(Topic.BATTERY, struct.pack("<HhiBB", 12000, 250, -1000, 82, 0), 1)
        self.assertEqual(sample.data.percent, 82)
        esc = decode(Topic.ESC, struct.pack("<8h4I4B", *range(16)), 2)
        self.assertEqual(esc.data.speed_rpm, (0, 1, 2, 3))
        self.assertEqual(esc.data.angle_raw, (4, 5, 6, 7))
        self.assertEqual(esc.data.counters, (8, 9, 10, 11))
        self.assertEqual(esc.data.state, (12, 13, 14, 15))

    def test_bad_telemetry_length(self):
        with self.assertRaises(ProtocolError):
            decode(Topic.IMU, b"short", 1)

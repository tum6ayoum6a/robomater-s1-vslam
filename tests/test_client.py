import asyncio
import struct
import unittest

from fake_robot import FakeRobot

from robomaster_async import (
    ActionFailed,
    CommandRejected,
    CommandTimeout,
    ConnectionClosed,
    ConnectionConfig,
    Mode,
    Robot,
    Topic,
)
from robomaster_async.streams import SampleStream
from robomaster_async.transport import UDPClient
from robomaster_async.wire import ROBOT_HOST, SDK_HOST, Packet


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        loop = asyncio.get_running_loop()
        self.fake = FakeRobot()
        self.server, _ = await loop.create_datagram_endpoint(
            lambda: self.fake, local_addr=("127.0.0.1", 0)
        )
        self.port = self.server.get_extra_info("sockname")[1]
        self.robots = []

    def robot(self, **options):
        defaults = dict(
            robot_ip="127.0.0.1",
            local_ip="127.0.0.1",
            command_port=self.port,
            proxy_port=self.port,
            command_timeout=0.15,
            action_timeout=0.3,
            heartbeat_interval=0.05,
        )
        defaults.update(options)
        robot = Robot(ConnectionConfig(**defaults))
        self.robots.append(robot)
        return robot

    async def asyncTearDown(self):
        for robot in self.robots:
            await robot.close()
        self.fake.close()
        await asyncio.sleep(0)

    async def test_both_modes_and_startup_order(self):
        for conn_type in ("ap", "sta"):
            async with self.robot(conn_type=conn_type) as robot:
                self.assertEqual(await robot.get_mode(), Mode.CHASSIS_LEAD)
                self.assertEqual(await robot.firmware_version(), "01.01.0305")
            route = next(p for p in reversed(self.fake.commands) if p.cmdid == 0xD4)
            self.assertEqual(route.payload[2], int(conn_type == "sta"))
            self.assertEqual(route.payload[4:8], b"\x7f\x00\x00\x01")
        commands = [p.cmdid for p in self.fake.commands]
        self.assertLess(commands.index(0xD1), commands.index(0x46))
        startup = [p for p in self.fake.commands if p.cmdid in (0x46, 0xB2)]
        self.assertEqual(
            [(p.cmdid, p.payload[0]) for p in startup[:4]],
            [(0x46, 0), (0xB2, startup[1].payload[0]), (0x46, 0), (0x46, 2)],
        )
        self.assertFalse(robot.is_connected)

    async def test_recenter_waits_for_terminal_push(self):
        self.fake.action_delay = 0.09
        async with self.robot(prepare_on_connect=False) as robot:
            action = asyncio.create_task(robot.gimbal.recenter())
            await asyncio.sleep(0.025)
            self.assertFalse(action.done(), "ACK alone must not complete physical action")
            result = await action
            self.assertEqual(result.yaw_deg, 0)

    async def test_push_before_ack_is_not_lost(self):
        self.fake.early_action_push = True
        async with self.robot() as robot:
            self.assertTrue(robot.is_connected)

    async def test_failed_centering_aborts_startup(self):
        self.fake.action_state = 2
        robot = self.robot()
        with self.assertRaises(ActionFailed):
            await robot.connect()
        self.assertFalse(robot.is_connected)
        self.assertFalse(any(p.cmdid == 0x46 and p.payload == b"\x02" for p in self.fake.commands))

    async def test_prepare_waits_for_centering_before_follow_mode(self):
        self.fake.action_delay = 0.09
        async with self.robot(prepare_on_connect=False) as robot:
            task = asyncio.create_task(robot.prepare())
            await asyncio.sleep(0.025)
            self.assertFalse(task.done())
            self.assertEqual(self.fake.mode, 0)
            self.assertFalse(
                any(p.cmdid == 0x46 and p.payload == b"\x02" for p in self.fake.commands)
            )
            await task
            self.assertEqual(self.fake.mode, 2)

    async def test_action_timeout_marks_outcome_unknown(self):
        self.fake.omit_action_push = True
        async with self.robot(prepare_on_connect=False) as robot:
            with self.assertRaises(CommandTimeout):
                await robot.gimbal.recenter(timeout=0.03)
            with self.assertRaises(ActionFailed):
                await robot.gimbal.recenter()

    async def test_telemetry_units_bounded_stream_and_unsubscribe(self):
        async with self.robot() as robot:
            async with await robot.subscribe(Topic.IMU, frequency=50, capacity=2) as sub:
                values = (1, 2, 3, 4, 5, 6)
                for _ in range(4):
                    self.fake.telemetry(sub.msg_id, struct.pack("<6f", *values))
                await asyncio.sleep(0.02)
                self.assertEqual(sub.dropped, 2)
                sample = await sub.get(timeout=0.1)
                self.assertEqual(sample.data.gyro_z, 6)
                self.assertGreater(sample.received_monotonic_ns, 0)
                self.assertEqual(len(sample.raw_payload), 24)
            self.assertNotIn(sub.msg_id, self.fake.subscriptions)

    async def test_cancelling_drive_sends_stop(self):
        async with self.robot() as robot:
            task = asyncio.create_task(robot.chassis.drive_for(x=0.1, duration=2))
            await asyncio.sleep(0.02)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.01)
            speeds = [p for p in self.fake.commands if p.cmdid == 0x21]
            self.assertEqual(struct.unpack("<3f", speeds[-1].payload), (0, 0, 0))

    async def test_explicit_stop_prevents_speed_refresh(self):
        async with self.robot() as robot:
            task = asyncio.create_task(robot.chassis.drive_for(x=0.1, duration=2))
            await asyncio.sleep(0.02)
            await robot.chassis.stop()
            await task
            speeds = [
                struct.unpack("<3f", p.payload) for p in self.fake.commands if p.cmdid == 0x21
            ]
            self.assertNotEqual(speeds[0][0], 0)
            self.assertTrue(all(s == (0, 0, 0) for s in speeds[1:]))

    async def test_heartbeat_failure_reaches_consumer(self):
        async with self.robot() as robot:
            sub = await robot.subscribe(Topic.IMU)
            self.fake.drop_commands.add((0x3F, 0xD5))
            with self.assertRaises(ConnectionClosed):
                await sub.__anext__()
            self.assertFalse(robot.is_connected)

    async def test_raw_video_and_stream_disable(self):
        received = asyncio.Event()

        async def video(reader, writer):
            writer.write(b"\x00\x00\x00\x01h264-test")
            await writer.drain()
            received.set()
            await reader.read()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(video, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            async with self.robot(video_port=port) as robot:
                await robot.camera.start(decode=False)
                chunk = await robot.camera.chunks.get(timeout=0.3)
                self.assertEqual(chunk.data, b"\x00\x00\x00\x01h264-test")
                await robot.camera.stop()
                controls = [p.payload[:2] for p in self.fake.commands if p.cmdid == 0xD2]
                self.assertEqual(controls, [b"\x01\x01", b"\x02\x01", b"\x02\x00", b"\x01\x00"])

    async def test_ack_correlation_timeout_no_retry_and_cancel(self):
        client = await UDPClient.open(("127.0.0.1", self.port), ("127.0.0.1", 0))
        try:
            self.fake.drop_commands.add((0x3F, 0x47))
            task = asyncio.create_task(client.request(ROBOT_HOST, 0x3F, 0x47, timeout=0.04))
            await asyncio.sleep(0.005)
            pending = next(iter(client.pending))
            wrong = Packet(ROBOT_HOST, SDK_HOST, pending[1] + 1, 0x3F, 0x47, b"\x00\x02", True, 0)
            client.datagram_received(wrong.pack(), None)
            with self.assertRaises(CommandTimeout):
                await task
            self.assertFalse(client.pending)
            self.assertEqual(sum(p.cmdid == 0x47 for p in self.fake.commands), 1)
            task = asyncio.create_task(client.request(ROBOT_HOST, 0x3F, 0x47))
            await asyncio.sleep(0.005)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(client.pending)
        finally:
            client.close()

    async def test_invalid_action_timeout_does_not_leave_active_future(self):
        async with self.robot() as robot:
            with self.assertRaises(ValueError):
                await robot.gimbal.recenter(timeout=-1)
            self.assertIsNone(robot.gimbal._active)
            await robot.gimbal.recenter()

    async def test_concurrent_gimbal_actions_are_rejected(self):
        async with self.robot() as robot:
            self.fake.action_delay = 0.05
            task = asyncio.create_task(robot.gimbal.recenter())
            await asyncio.sleep(0.005)
            with self.assertRaises(RuntimeError):
                await robot.gimbal.moveto(pitch=5)
            await task

    async def test_rejected_command_is_not_success(self):
        async with self.robot() as robot:
            self.fake.reject_commands.add((0x3F, 0x46))
            with self.assertRaises(CommandRejected):
                await robot.set_mode(Mode.FREE)


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_close_wakes_blocked_consumer(self):
        stream = SampleStream(1)
        task = asyncio.create_task(stream.get())
        await asyncio.sleep(0)
        stream.finish()
        with self.assertRaises(ConnectionClosed):
            await task

    async def test_stream_timeout(self):
        with self.assertRaises(TimeoutError):
            await SampleStream(1).get(timeout=0.01)

    async def test_validation(self):
        for args in (
            {"conn_type": "usb"},
            {"local_ip": "0.0.0.0"},
            {"command_timeout": float("nan")},
            {"local_port": -1},
            {"local_port": 1.5},
            {"command_port": True},
        ):
            with self.assertRaises(ValueError):
                ConnectionConfig(**args)

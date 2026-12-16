"""Minimal asynchronous RoboMaster EP client; no dependency on DJI's Python package."""

import asyncio
import errno
import ipaddress
import logging
import math
import random
import socket
import struct
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum

from .discovery import discover
from .errors import ActionFailed, CommandTimeout, ConnectionClosed, ProtocolError
from .streams import SampleStream
from .telemetry import UIDS, TelemetrySample, Topic, decode
from .transport import UDPClient
from .wire import CHASSIS_HOST, GIMBAL_HOST, ROBOT_HOST, SDK_HOST, Packet

log = logging.getLogger(__name__)


class Mode(StrEnum):
    FREE = "free"
    GIMBAL_LEAD = "gimbal_lead"
    CHASSIS_LEAD = "chassis_lead"


MODES = (Mode.FREE, Mode.GIMBAL_LEAD, Mode.CHASSIS_LEAD)


def bounded(name: str, value: float, low: float, high: float) -> float:
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite and in [{low}, {high}]")
    return value


@dataclass(frozen=True, slots=True)
class ConnectionConfig:
    conn_type: str = "sta"
    robot_ip: str | None = None
    local_ip: str | None = None
    local_port: int = 0
    command_port: int = 20020
    proxy_port: int = 30030
    video_port: int = 40921
    command_timeout: float = 3.0
    action_timeout: float = 15.0
    heartbeat_interval: float = 1.0
    prepare_on_connect: bool = True

    def __post_init__(self):
        if self.conn_type not in ("sta", "ap"):
            raise ValueError("conn_type must be 'sta' (router) or 'ap' (robot hotspot)")
        for value in (self.robot_ip, self.local_ip):
            if value is not None:
                ipaddress.IPv4Address(value)
                if value == "0.0.0.0":
                    raise ValueError("Use None for automatic IP selection; 0.0.0.0 is not routable")
        for name in ("command_timeout", "action_timeout", "heartbeat_interval"):
            bounded(name, getattr(self, name), 0.01, 3600)
        for name in ("command_port", "proxy_port", "video_port"):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= 65535:
                raise ValueError(f"Invalid {name}")
        if type(self.local_port) is not int or not 0 <= self.local_port <= 65535:
            raise ValueError("Invalid local_port")


@dataclass(frozen=True, slots=True)
class ActionResult:
    action_id: int
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


class Subscription(SampleStream[TelemetrySample]):
    def __init__(self, robot: "Robot", topic: Topic, msg_id: int, capacity: int):
        super().__init__(capacity)
        self.robot, self.topic, self.msg_id = robot, topic, msg_id
        self.closed = False

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.robot._subscriptions.pop(self.msg_id, None)
        self.finish()
        if self.robot.is_connected:
            await self.robot._request(ROBOT_HOST, 0x48, 0x04, bytes((0, SDK_HOST, self.msg_id)))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()


class Chassis:
    def __init__(self, robot: "Robot"):
        self.robot = robot
        self._moving: asyncio.Task | None = None
        self._generation = 0

    def _send_speed(self, x: float, y: float, z: float) -> None:
        self.robot._client_required().push(CHASSIS_HOST, 0x3F, 0x21, struct.pack("<fff", x, y, z))

    async def stop(self) -> None:
        """Stop any active drive_for loop and send zero speed (unacknowledged wire command)."""
        self._generation += 1
        self._send_speed(0, 0, 0)
        # Give the event loop a chance to flush the UDP send.
        await asyncio.sleep(0)

    async def drive_for(
        self, *, x: float = 0, y: float = 0, z: float = 0, duration: float = 1.0
    ) -> None:
        """Send speed at 10 Hz for a bounded duration; stop in finally.

        x/y: m/s, z: deg/s, robot frame as in DJI. No proof of physical motion or stop.
        """
        bounded("x", x, -3.5, 3.5)
        bounded("y", y, -3.5, 3.5)
        bounded("z", z, -600, 600)
        bounded("duration", duration, 0.01, 30)
        if self._moving is not None:
            raise RuntimeError("A chassis drive is already active")
        self._moving = asyncio.current_task()
        generation = self._generation
        deadline = asyncio.get_running_loop().time() + duration
        try:
            while generation == self._generation:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                self._send_speed(x, y, z)
                await asyncio.sleep(min(0.1, remaining))
        finally:
            self._moving = None
            if self.robot.is_connected:
                await self.stop()


class Gimbal:
    def __init__(self, robot: "Robot"):
        self.robot = robot
        self._lock = asyncio.Lock()
        self._next_id = 0
        self._active: tuple[int, asyncio.Future[ActionResult]] | None = None
        self._uncertain = False

    async def stop(self) -> None:
        """Send zero angular speed. Does not guarantee cancellation of a positional action."""
        self.robot._client_required().push(
            GIMBAL_HOST, 4, 0x0C, struct.pack("<hhhBB", 0, 0, 0, 0xDC, 0)
        )
        await asyncio.sleep(0)

    async def recenter(self, *, speed: float = 60, timeout: float | None = None) -> ActionResult:
        """Center yaw/pitch and await terminal success, not just the command ACK."""
        bounded("speed", speed, 1, 540)
        body = bytes((5,)) + struct.pack("<HHH", round(speed), 0, round(speed))
        return await self._run(0xB2, body, timeout)

    async def moveto(
        self, *, pitch: float = 0, yaw: float = 0, speed: float = 30, timeout: float | None = None
    ) -> ActionResult:
        """DJI target coordinates: yaw relative chassis, pitch ground reference (coord=4).

        CHASSIS_LEAD ignores yaw control; use FREE explicitly for independent yaw.
        """
        bounded("pitch", pitch, -20, 35)
        bounded("yaw", yaw, -250, 250)
        bounded("speed", speed, 1, 540)
        body = bytes((5 | (4 << 3),))
        body += struct.pack(
            "<hhhHHHH", round(yaw * 10), 0, round(pitch * 10), 0, round(speed), 0, round(speed)
        )
        return await self._run(0xB0, body, timeout)

    async def _run(self, cmdid: int, body: bytes, timeout: float | None) -> ActionResult:
        if self._lock.locked():
            raise RuntimeError("A gimbal action is already active")
        if self._uncertain:
            raise ActionFailed(
                "Previous action outcome unknown; close and reconnect before retrying"
            )
        if self._next_id >= 255:
            raise ActionFailed("Action IDs exhausted; reconnect to avoid stale push ID reuse")
        deadline = self.robot.config.action_timeout if timeout is None else timeout
        bounded("timeout", deadline, 0.01, 3600)
        async with self._lock:
            self._next_id += 1
            action_id = self._next_id
            future = asyncio.get_running_loop().create_future()
            self._active = (action_id, future)
            try:
                async with asyncio.timeout(deadline):
                    response = await self.robot._request(
                        GIMBAL_HOST, 0x3F, cmdid, bytes((action_id, 2 << 2)) + body
                    )
                    if len(response) < 2:
                        raise ProtocolError("Missing action acceptance code")
                    if response[1] == 1:
                        raise ActionFailed("Robot rejected gimbal action")
                    if response[1] == 2:
                        # Firmware says already completed; no measured angles in this ACK.
                        return ActionResult(action_id, float("nan"), float("nan"), float("nan"))
                    if response[1] != 0:
                        raise ProtocolError(f"Unknown action acceptance code {response[1]}")
                    return await future
            except TimeoutError as exc:
                self._uncertain = True
                if self.robot.is_connected:
                    with suppress(Exception):
                        await self.stop()
                raise CommandTimeout("Gimbal action timed out; physical outcome unknown") from exc
            except BaseException:
                self._uncertain = True
                if self.robot.is_connected:
                    with suppress(Exception):
                        await self.stop()
                raise
            finally:
                self._active = None
                if not future.done():
                    future.cancel()
                elif not future.cancelled():
                    future.exception()  # Consume a push failure racing a rejected ACK.

    def _push(self, payload: bytes) -> None:
        if len(payload) != 9:
            raise ProtocolError("Invalid gimbal action push length")
        action_id, percent, flags, yaw, roll, pitch = struct.unpack("<BBBhhh", payload)
        if self._active is None or self._active[0] != action_id:
            return
        future = self._active[1]
        if future.done():
            return
        state = flags & 3
        if state == 1:
            future.set_result(ActionResult(action_id, yaw / 10, pitch / 10, roll / 10))
        elif state == 2:
            future.set_exception(ActionFailed(f"Gimbal action {action_id} failed at {percent}%"))


class Robot:
    def __init__(self, config: ConnectionConfig | None = None):
        self.config = config or ConnectionConfig()
        self._client: UDPClient | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._subscriptions: dict[int, Subscription] = {}
        self._next_subscription = 20
        self._closing = False
        self._close_lock = asyncio.Lock()
        self._used = False
        self.ip: str | None = None
        self.local_address: tuple[str, int] | None = None
        self.chassis = Chassis(self)
        self.gimbal = Gimbal(self)
        from .video import Camera

        self.camera = Camera(self)

    @property
    def is_connected(self) -> bool:
        return self._client is not None and not self._client.closed

    def _client_required(self) -> UDPClient:
        if not self.is_connected:
            raise ConnectionClosed("Robot is not connected")
        assert self._client is not None
        return self._client

    async def _request(self, target, cmdset, cmdid, payload=b"", **kwargs) -> bytes:
        return await self._client_required().request(
            target, cmdset, cmdid, payload, timeout=self.config.command_timeout, **kwargs
        )

    async def connect(self) -> None:
        """Connect once. By default this moves the gimbal: FREE, recenter, then CHASSIS_LEAD."""
        if self._used or self._closing:
            raise RuntimeError("Create a new Robot instance for each connection")
        self._used = True
        config = self.config
        self.ip = config.robot_ip
        if self.ip is None:
            self.ip = "192.168.2.1" if config.conn_type == "ap" else await discover()
        local_ip = config.local_ip
        if local_ip is None:
            # UDP connect selects a route without sending a packet or resolving hostnames.
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect((self.ip, config.command_port))
                local_ip = probe.getsockname()[0]
        try:
            ports = (
                [config.local_port] if config.local_port else random.sample(range(10100, 10501), 20)
            )
            for port in ports:
                try:
                    self._client = await UDPClient.open(
                        (self.ip, config.command_port), (local_ip, port)
                    )
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EADDRINUSE, 10048) or port == ports[-1]:
                        raise
            self._client.on_push = self._push
            self.local_address = self._client.transport.get_extra_info("sockname")
            proxy = await UDPClient.open((self.ip, config.proxy_port), (local_ip, 0))
            try:
                payload = bytes((0, SDK_HOST, int(config.conn_type == "sta"), 0))
                payload += socket.inet_aton(local_ip) + struct.pack("<H", self.local_address[1])
                response = await proxy.request(
                    ROBOT_HOST, 0x3F, 0xD4, payload, timeout=config.command_timeout
                )
                if len(response) < 2:
                    raise ProtocolError("Missing SDK route state")
                if response[1] == 1:
                    raise ConnectionClosed(
                        "Robot SDK service busy; close RoboMaster app/other SDK clients"
                    )
                if response[1] not in (0, 2):
                    raise ProtocolError(f"Unexpected SDK route state: {response.hex()}")
                if response[1] == 2:
                    if len(response) < 6:
                        raise ProtocolError("Missing route-assigned local IP")
                    assigned = socket.inet_ntoa(response[2:6])
                    if assigned != local_ip:
                        raise ConnectionClosed(
                            f"Robot selected PC IP {assigned}, bound to {local_ip}; "
                            "specify correct local_ip and reconnect"
                        )
            finally:
                proxy.close()
            log.info(
                "SDK route established mode=%s robot=%s local=%s",
                config.conn_type,
                self.ip,
                self.local_address,
            )
            await self._request(ROBOT_HOST, 0x3F, 0xD1, b"\x01")
            self._heartbeat_task = asyncio.create_task(self._heartbeat(), name="rm-heartbeat")
            await self._request(ROBOT_HOST, 0x48, 0x02, bytes((SDK_HOST,)))
            await self._request(
                ROBOT_HOST, 0x48, 0x01, struct.pack("<BI", SDK_HOST, 0x03000000), accepted=(0, 0x50)
            )
            if config.prepare_on_connect:
                await self.prepare()
        except BaseException:
            await self.close()
            raise

    async def prepare(self) -> ActionResult:
        """Center independently in FREE, then enable and verify CHASSIS_LEAD."""
        await self.set_mode(Mode.FREE)
        result = await self.gimbal.recenter()
        await self.set_mode(Mode.CHASSIS_LEAD)
        if await self.get_mode() != Mode.CHASSIS_LEAD:
            raise ProtocolError("Robot did not switch to CHASSIS_LEAD")
        log.info("Startup complete: recenter succeeded, then CHASSIS_LEAD enabled")
        return result

    async def set_mode(self, mode: Mode | str) -> None:
        mode = Mode(mode)
        # Follow DJI: reset FREE before either follow mode.
        if mode != Mode.FREE:
            await self._request(ROBOT_HOST, 0x3F, 0x46, b"\x00")
        await self._request(ROBOT_HOST, 0x3F, 0x46, bytes((MODES.index(mode),)))

    async def get_mode(self) -> Mode:
        response = await self._request(ROBOT_HOST, 0x3F, 0x47)
        if len(response) < 2 or response[1] >= len(MODES):
            raise ProtocolError("Invalid robot mode response")
        return MODES[response[1]]

    async def firmware_version(self) -> str:
        response = await self._request(40, 0, 0x4F, bytes((4, 0, 0, 0, 0, 255, 255, 255, 255)))
        if len(response) < 13:
            raise ProtocolError("Truncated product version response")
        cc, bb, aa = struct.unpack_from("<HBB", response, 9)
        return f"{aa:02d}.{bb:02d}.{cc:04d}"

    async def subscribe(
        self, topic: Topic | str, *, frequency: int = 10, capacity: int = 100
    ) -> Subscription:
        topic = Topic(topic)
        if type(frequency) is not int or frequency not in (1, 5, 10, 20, 50):
            raise ValueError("frequency must be one of 1, 5, 10, 20, 50 Hz")
        if any(sub.topic == topic for sub in self._subscriptions.values()):
            raise ValueError(f"Already subscribed to {topic}; share a single consumer explicitly")
        if self._next_subscription >= 255:
            raise RuntimeError("Subscription IDs exhausted; reconnect")
        self._next_subscription += 1
        msg_id = self._next_subscription
        sub = Subscription(self, topic, msg_id, capacity)
        self._subscriptions[msg_id] = sub
        # Match DJI's timestamp=0 / stop_when_disconnect=0 wire flags.
        payload = bytes((SDK_HOST, msg_id, 0, 0, 1))
        payload += struct.pack("<QH", UIDS[topic], frequency)
        try:
            await self._request(ROBOT_HOST, 0x48, 3, payload)
        except BaseException:
            self._subscriptions.pop(msg_id, None)
            sub.finish()
            # A timeout can still leave a server-side subscription. Node reset on close cleans it.
            raise
        return sub

    def _push(self, packet: Packet) -> None:
        if (packet.sender, packet.cmdset, packet.cmdid) == (GIMBAL_HOST, 0x3F, 0xB1):
            self.gimbal._push(packet.payload)
        elif (packet.cmdset, packet.cmdid) == (0x48, 8):
            if len(packet.payload) < 2:
                raise ProtocolError("Truncated subscription push")
            sub = self._subscriptions.get(packet.payload[1])
            if sub is not None:
                sub.publish(decode(sub.topic, packet.payload[2:], packet.sequence))

    async def _heartbeat(self) -> None:
        try:
            while True:
                await self._request(ROBOT_HOST, 0x3F, 0xD5)
                await asyncio.sleep(self.config.heartbeat_interval)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error("Heartbeat failed: %s", exc)
            self._client.fail(ConnectionClosed(f"Heartbeat failed: {exc}"))
            for sub in self._subscriptions.values():
                sub.finish(ConnectionClosed(f"Heartbeat failed: {exc}"))
            active = self.gimbal._active
            if active is not None and not active[1].done():
                active[1].set_exception(ConnectionClosed("Heartbeat failed"))

    async def close(self) -> None:
        """Best-effort stop, disable streams/subscriptions and SDK, then close transport."""
        async with self._close_lock:
            if self._closing:
                return
            self._closing = True
            if self._heartbeat_task:
                self._heartbeat_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._heartbeat_task
            moving = self.chassis._moving
            if moving is not None and moving is not asyncio.current_task():
                moving.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await moving
            for stop in (self.chassis.stop, self.gimbal.stop, self.camera.stop):
                try:
                    await stop()
                except Exception as exc:
                    log.warning("Cleanup %s: %s", stop.__qualname__, exc)
            for sub in self._subscriptions.values():
                sub.finish()
                sub.closed = True
            self._subscriptions.clear()
            if self.is_connected:
                for cmdset, cmdid, payload in (
                    (0x48, 2, bytes((SDK_HOST,))),
                    (0x3F, 0xD1, b"\x00"),
                ):
                    try:
                        await self._request(ROBOT_HOST, cmdset, cmdid, payload)
                    except Exception as exc:
                        log.warning("SDK cleanup: %s", exc)
            if self.gimbal._active is not None and not self.gimbal._active[1].done():
                self.gimbal._active[1].set_exception(ConnectionClosed("Robot closed"))
            if self._client:
                self._client.close()

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *args):
        await self.close()

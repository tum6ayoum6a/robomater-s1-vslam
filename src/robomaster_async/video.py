"""H.264 over TCP, optional PyAV decoder. No libmedia_codec or OpenCV in core."""

import asyncio
import logging
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .errors import ConnectionClosed, RoboMasterError
from .streams import SampleStream
from .wire import CAMERA_HOST

if TYPE_CHECKING:
    from .robot import Robot

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VideoFrame:
    index: int
    decoded_monotonic_ns: int
    decoded_unix_ns: int
    image: Any  # numpy.ndarray, BGR uint8; imported lazily by the decoder


@dataclass(frozen=True, slots=True)
class H264Chunk:
    received_monotonic_ns: int
    received_unix_ns: int
    data: bytes  # TCP fragment, not necessarily a complete NAL or frame


class Camera:
    def __init__(self, robot: "Robot"):
        self.robot = robot
        self.frames: SampleStream[VideoFrame] = SampleStream(2)
        self.chunks: SampleStream[H264Chunk] = SampleStream(128)
        self._writer: asyncio.StreamWriter | None = None
        self._task: asyncio.Task | None = None
        self._enabled = False
        self._stopping = False
        self._codec = None
        self._lock = asyncio.Lock()
        self._index = 0
        self._resolution = 0
        self.last_error: Exception | None = None

    async def _control(self, ctrl: int, enabled: bool) -> None:
        await self.robot._request(
            CAMERA_HOST, 0x3F, 0xD2, bytes((ctrl, int(enabled), self._resolution))
        )

    async def start(
        self,
        *,
        resolution: str = "720p",
        decode: bool = True,
        frame_capacity: int = 2,
        chunk_capacity: int = 128,
    ) -> None:
        """Start video. decode=False exposes raw H264 chunks without third-party packages.

        Exactly one consumer per stream. Bounded buffers drop oldest items on overflow.
        Raw recording must treat chunks.dropped > 0 as an incomplete recording.
        """
        if resolution not in ("720p", "360p", "540p"):
            raise ValueError("resolution must be 720p, 360p or 540p")
        async with self._lock:
            if self._enabled:
                raise RuntimeError("Video is already started; stop it before restarting")
            codec = None
            if decode:
                try:
                    import av
                except ImportError as exc:
                    raise RoboMasterError(
                        "Install the package dependencies to decode video"
                    ) from exc
                codec = av.CodecContext.create("h264", "r")
            self.frames = SampleStream(frame_capacity)
            self.chunks = SampleStream(chunk_capacity)
            self._index = 0
            self.last_error = None
            self._codec = codec
            self._resolution = ("720p", "360p", "540p").index(resolution)
            # Mark before the first command: even an ACK timeout can have enabled the stream.
            self._enabled = True
            self._stopping = False
            try:
                await self._control(1, True)
                await self._control(2, True)
                async with asyncio.timeout(self.robot.config.command_timeout):
                    reader, self._writer = await asyncio.open_connection(
                        self.robot.ip,
                        self.robot.config.video_port,
                        local_addr=(self.robot.local_address[0], 0),
                    )
                self._task = asyncio.create_task(self._read(reader), name="rm-video")
            except BaseException:
                await self._stop_unlocked()
                raise

    @staticmethod
    def _decode(codec, data: bytes) -> list:
        # Called serially in one worker at a time. Incremental parser handles arbitrary TCP cuts.
        result = []
        for packet in codec.parse(data):
            for frame in codec.decode(packet):
                result.append(frame.to_ndarray(format="bgr24"))
        return result

    async def _read(self, reader: asyncio.StreamReader) -> None:
        error = None
        try:
            while True:
                # Idle timeout is a stream failure, never an unbounded hang.
                async with asyncio.timeout(5):
                    data = await reader.read(65536)
                if not data:
                    raise ConnectionClosed("Robot closed video TCP stream")
                if self._codec is None:
                    self.chunks.publish(H264Chunk(time.monotonic_ns(), time.time_ns(), data))
                else:
                    # Keep the event loop responsive while FFmpeg decodes on a worker thread.
                    for image in await asyncio.to_thread(self._decode, self._codec, data):
                        self._index += 1
                        self.frames.publish(
                            VideoFrame(self._index, time.monotonic_ns(), time.time_ns(), image)
                        )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._stopping:
                error = exc
                self.last_error = exc
                log.error("Video reader failed: %s", exc)
        finally:
            self.frames.finish(error)
            self.chunks.finish(error)

    async def _stop_unlocked(self) -> None:
        self._stopping = True
        # Close the TCP writer before cancelling the reader.
        if self._writer:
            self._writer.close()
            with suppress(Exception):
                async with asyncio.timeout(2):
                    await self._writer.wait_closed()
            self._writer = None
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self.frames.finish()
        self.chunks.finish()
        if self._enabled and self.robot.is_connected:
            for ctrl in (2, 1):
                try:
                    await self._control(ctrl, False)
                except Exception as exc:
                    log.warning("Video disable ctrl=%d failed: %s", ctrl, exc)
        self._enabled = False
        # A cancelled to_thread may still finish a short decode, holding its own codec reference.
        self._codec = None

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_unlocked()

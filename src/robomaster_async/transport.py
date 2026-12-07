"""Asynchronous UDP command transport with exact ACK correlation."""

import asyncio
import logging
from collections.abc import Callable

from .errors import CommandRejected, CommandTimeout, ConnectionClosed, ProtocolError
from .wire import SDK_HOST, Packet, unpack_datagram

log = logging.getLogger(__name__)


class UDPClient(asyncio.DatagramProtocol):
    def __init__(self) -> None:
        self.transport: asyncio.DatagramTransport | None = None
        self.pending: dict[tuple[int, int, int, int], asyncio.Future[Packet]] = {}
        self.on_push: Callable[[Packet], None] = lambda packet: None
        self.sequence = 10000
        self.closed = False
        self.failure: Exception | None = None
        self.rx_packets = 0
        self.invalid_packets = 0
        self.tx_packets = 0

    @classmethod
    async def open(cls, remote: tuple[str, int], local: tuple[str, int]) -> "UDPClient":
        client = cls()
        await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: client, local_addr=local, remote_addr=remote
        )
        return client

    def connection_made(self, transport) -> None:
        self.transport = transport

    def connection_lost(self, exc) -> None:
        self.fail(ConnectionClosed(f"UDP transport lost: {exc}"))

    def error_received(self, exc) -> None:
        self.fail(ConnectionClosed(f"UDP error: {exc}"))

    def fail(self, exc: Exception) -> None:
        self.closed = True
        self.failure = exc
        for future in list(self.pending.values()):
            if not future.done():
                future.set_exception(exc)

    def datagram_received(self, data: bytes, addr) -> None:
        try:
            packets = unpack_datagram(data)
        except ProtocolError:
            self.invalid_packets += 1
            log.warning("Discarding invalid UDP packet", exc_info=True)
            return
        for packet in packets:
            if packet.receiver != SDK_HOST:
                continue
            self.rx_packets += 1
            log.debug(
                "RX src=%02x seq=%d cmd=%02x/%02x ack=%s payload=%s",
                packet.sender,
                packet.sequence,
                packet.cmdset,
                packet.cmdid,
                packet.is_ack,
                packet.payload.hex(),
            )
            if packet.is_ack:
                key = (packet.sender, packet.sequence, packet.cmdset, packet.cmdid)
                future = self.pending.get(key)
                if future is not None and not future.done():
                    future.set_result(packet)
            else:
                try:
                    self.on_push(packet)
                except Exception:
                    log.exception("Push handler failed")

    def make_packet(
        self, target: int, cmdset: int, cmdid: int, payload: bytes, need_ack: int = 2
    ) -> Packet:
        # Never reuse an ID belonging to an outstanding command.
        for _ in range(10001):
            self.sequence = 10000 if self.sequence >= 20000 else self.sequence + 1
            if all(key[1] != self.sequence for key in self.pending):
                return Packet(
                    SDK_HOST, target, self.sequence, cmdset, cmdid, payload, need_ack=need_ack
                )
        raise RuntimeError("Command sequence space exhausted")

    def send(self, packet: Packet) -> None:
        if self.closed or self.transport is None:
            raise ConnectionClosed(str(self.failure or "Transport is not connected"))
        log.debug(
            "TX dst=%02x seq=%d cmd=%02x/%02x payload=%s",
            packet.receiver,
            packet.sequence,
            packet.cmdset,
            packet.cmdid,
            packet.payload.hex(),
        )
        self.transport.sendto(packet.pack())
        self.tx_packets += 1

    async def request(
        self,
        target: int,
        cmdset: int,
        cmdid: int,
        payload: bytes = b"",
        *,
        timeout: float = 3.0,
        accepted: tuple[int, ...] = (0,),
    ) -> bytes:
        packet = self.make_packet(target, cmdset, cmdid, payload)
        key = (target, packet.sequence, cmdset, cmdid)
        future = asyncio.get_running_loop().create_future()
        self.pending[key] = future
        try:
            self.send(packet)
            try:
                async with asyncio.timeout(timeout):
                    response = await future
            except TimeoutError as exc:
                raise CommandTimeout(
                    f"ACK timeout cmd={cmdset:02x}/{cmdid:02x} seq={packet.sequence}; "
                    "execution outcome unknown; command was not retried"
                ) from exc
            if not response.payload:
                raise ProtocolError("Empty command acknowledgement")
            if response.payload[0] not in accepted:
                raise CommandRejected(
                    f"cmd={cmdset:02x}/{cmdid:02x} retcode=0x{response.payload[0]:02x}"
                )
            return response.payload
        finally:
            self.pending.pop(key, None)
            if not future.done():
                future.cancel()

    def push(self, target: int, cmdset: int, cmdid: int, payload: bytes) -> None:
        self.send(self.make_packet(target, cmdset, cmdid, payload, need_ack=0))

    def close(self) -> None:
        self.fail(ConnectionClosed("Client closed"))
        if self.transport:
            self.transport.close()

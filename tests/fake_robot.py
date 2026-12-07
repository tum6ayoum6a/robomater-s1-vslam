"""Small loopback robot. It tests client lifecycle, not real firmware compatibility."""

import asyncio
import struct

from robomaster_async.wire import GIMBAL_HOST, ROBOT_HOST, SDK_HOST, Packet, unpack


class FakeRobot(asyncio.DatagramProtocol):
    def __init__(self):
        self.transport = None
        self.commands = []
        self.mode = 0
        self.drop_commands = set()
        self.reject_commands = set()
        self.action_state = 1
        self.action_delay = 0.01
        self.action_accept = 0
        self.omit_action_push = False
        self.early_action_push = False
        self.handles = []
        self.client_address = None
        self.subscriptions = {}

    def connection_made(self, transport):
        self.transport = transport

    def reply(self, request, address, payload=b"\x00"):
        packet = Packet(
            request.receiver,
            request.sender,
            request.sequence,
            request.cmdset,
            request.cmdid,
            payload,
            is_ack=True,
            need_ack=0,
        )
        self.transport.sendto(packet.pack(), address)

    def push(self, cmdset, cmdid, payload, *, sender=ROBOT_HOST, address=None):
        self.transport.sendto(
            Packet(sender, SDK_HOST, 987, cmdset, cmdid, payload, need_ack=0).pack(),
            address or self.client_address,
        )

    def telemetry(self, msg_id, payload):
        self.push(0x48, 8, bytes((0, msg_id)) + payload)

    def datagram_received(self, data, address):
        packet = unpack(data)
        self.commands.append(packet)
        if (packet.cmdset, packet.cmdid) in self.drop_commands:
            return
        if packet.need_ack == 0:
            return
        if (packet.cmdset, packet.cmdid) in self.reject_commands:
            self.reply(packet, address, b"\x01")
            return
        payload = b"\x00"
        match (packet.cmdset, packet.cmdid):
            case (0x3F, 0xD4):
                payload = b"\x00\x00"
            case (0x3F, 0xD1):
                self.client_address = address
            case (0x3F, 0x46):
                self.mode = packet.payload[0]
            case (0x3F, 0x47):
                payload += bytes((self.mode,))
            case (0x3F, 0xB2) | (0x3F, 0xB0):
                payload += bytes((self.action_accept,))
                action_id = packet.payload[0]
                if not self.omit_action_push:
                    push = struct.pack("<BBBhhh", action_id, 100, self.action_state, 0, 0, 0)
                    if self.early_action_push:
                        self.push(0x3F, 0xB1, push, sender=GIMBAL_HOST, address=address)
                    else:
                        handle = asyncio.get_running_loop().call_later(
                            self.action_delay,
                            lambda: self.push(
                                0x3F, 0xB1, push, sender=GIMBAL_HOST, address=address
                            ),
                        )
                        self.handles.append(handle)
            case (0x48, 3):
                self.subscriptions[packet.payload[1]] = packet.payload
            case (0x48, 4):
                self.subscriptions.pop(packet.payload[2], None)
            case (0, 0x4F):
                payload += b"\x00" * 8 + struct.pack("<HBB", 305, 1, 1)
        self.reply(packet, address, payload)

    def close(self):
        for handle in self.handles:
            handle.cancel()
        self.transport.close()

"""Legacy SDK broadcast discovery (UDP 45678). Explicit robot IP is more reliable."""

import asyncio
import socket

from .errors import CommandTimeout


async def discover(timeout: float = 5.0, local_ip: str = "0.0.0.0") -> str:
    """Return first broadcaster IP. Use explicit IP when multiple robots share a LAN."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((local_ip, 45678))
        sock.setblocking(False)
        async with asyncio.timeout(timeout):
            _, address = await asyncio.get_running_loop().sock_recvfrom(sock, 2048)
            return address[0]
    except TimeoutError as exc:
        raise CommandTimeout("No SDK broadcast on UDP 45678; specify robot_ip explicitly") from exc
    finally:
        sock.close()

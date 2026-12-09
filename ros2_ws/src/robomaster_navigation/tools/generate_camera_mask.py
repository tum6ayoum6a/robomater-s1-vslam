#!/usr/bin/env python3
"""Generate a fixed ORB exclusion mask for the simulated 640x480 turret camera.

The barrel occupies approximately x=256..384, y=428..479 in the centered image.
Padding covers descriptor support near its silhouette. Recalibrate after camera changes.
"""

import struct
import zlib
from pathlib import Path


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


width, height = 640, 480
rows = []
for y in range(height):
    row = bytearray([255]) * width
    if y >= 396:
        row[224:417] = bytes(193)
    rows.append(b"\0" + row)
png = b"\x89PNG\r\n\x1a\n"
png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
png += chunk(b"IDAT", zlib.compress(b"".join(rows)))
png += chunk(b"IEND", b"")
Path(__file__).resolve().parents[1].joinpath("config/camera_mask.png").write_bytes(png)

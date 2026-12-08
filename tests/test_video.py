"""Optional real FFmpeg encode/decode test; skipped by dependency-free core installs."""

import importlib.util
import unittest
from fractions import Fraction

from robomaster_async.video import Camera

HAS_VIDEO = (
    importlib.util.find_spec("av") is not None and importlib.util.find_spec("numpy") is not None
)


@unittest.skipUnless(HAS_VIDEO, "Install package dependencies for the real H264 round-trip test")
class VideoDecoderTests(unittest.TestCase):
    def test_incremental_h264_parser_handles_arbitrary_tcp_boundaries(self):
        import av
        import numpy as np

        encoder = av.CodecContext.create("libx264", "w")
        encoder.width, encoder.height = 64, 48
        encoder.pix_fmt = "yuv420p"
        encoder.time_base = Fraction(1, 30)
        encoder.options = {"preset": "ultrafast", "tune": "zerolatency"}
        chunks = []
        for index in range(8):
            image = np.full((48, 64, 3), 40 + index * 15, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = index
            chunks.extend(bytes(packet) for packet in encoder.encode(frame))
        chunks.extend(bytes(packet) for packet in encoder.encode(None))
        bitstream = b"".join(chunks)
        decoder = av.CodecContext.create("h264", "r")
        images = []
        # Deliberately split inside headers and NAL units, far below a full frame size.
        for offset in range(0, len(bitstream), 7):
            images.extend(Camera._decode(decoder, bitstream[offset : offset + 7]))
        images.extend(Camera._decode(decoder, b""))
        images.extend(frame.to_ndarray(format="bgr24") for frame in decoder.decode(None))
        self.assertEqual(len(images), 8)
        self.assertTrue(all(image.shape == (48, 64, 3) for image in images))
        self.assertEqual(images[0].dtype, np.uint8)
        self.assertLess(abs(float(images[0].mean()) - 40), 5)
        self.assertLess(abs(float(images[-1].mean()) - 145), 5)

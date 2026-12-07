"""Hardware: H264 recording without dependencies, or decoded BGR preview/headless check."""

import asyncio
import time
from pathlib import Path

from common import config, parser, positive_seconds, run

from robomaster_async import Robot


async def main(args):
    cv2 = None
    if not args.record_h264 and not args.headless:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Install '.[preview]' or use --headless / --record-h264") from exc
    async with Robot(config(args)) as robot:
        await robot.camera.start(resolution=args.resolution, decode=not bool(args.record_h264))
        deadline = asyncio.get_running_loop().time() + args.seconds
        count, first, last = 0, None, None
        output = None
        try:
            if args.record_h264:
                path = Path(args.record_h264)
                path.parent.mkdir(parents=True, exist_ok=True)
                output = path.open("xb")
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                stream = robot.camera.chunks if output else robot.camera.frames
                try:
                    item = await stream.get(timeout=min(remaining, 5))
                except TimeoutError:
                    if asyncio.get_running_loop().time() >= deadline:
                        break
                    raise RuntimeError("No video for 5 seconds") from None
                if output:
                    await asyncio.to_thread(output.write, item.data)
                else:
                    if first is None:
                        print(
                            f"First BGR frame: shape={item.image.shape}, dtype={item.image.dtype}"
                        )
                    if cv2 is not None:
                        # GUI must run on main thread. waitKey(1) adds a small local delay.
                        cv2.imshow("RoboMaster camera (Q to exit)", item.image)
                        if cv2.waitKey(1) & 255 in (ord("q"), 27):
                            break
                now = time.monotonic()
                first = now if first is None else first
                last = now
                count += 1
            if not count:
                raise RuntimeError("Video produced no data")
            print(f"Received {'chunks' if output else 'frames'}: {count}; dropped={stream.dropped}")
            if not output and count > 1 and last > first:
                print(f"Host-consumed FPS: {(count - 1) / (last - first):.2f}")
            if output and stream.dropped:
                raise RuntimeError("H264 chunks were dropped; recording is incomplete")
        finally:
            if output:
                await asyncio.to_thread(output.close)
            await robot.camera.stop()
            if cv2 is not None:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    cli = parser("Hardware: camera preview or raw H264 capture (no chassis movement)")
    cli.add_argument("--seconds", type=positive_seconds, default=15)
    cli.add_argument("--resolution", choices=("360p", "540p", "720p"), default="720p")
    cli.add_argument("--headless", action="store_true", help="Decode and report FPS without GUI")
    cli.add_argument(
        "--record-h264", metavar="PATH", help="Record compressed stream; no PyAV needed"
    )
    run(main, cli.parse_args())

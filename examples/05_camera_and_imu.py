"""Hardware: camera and IMU concurrently; independent consumers in one event loop."""

import asyncio

from common import config, parser, positive_seconds, run

from robomaster_async import Robot, Topic


async def consume_imu(sub):
    count = 0
    while True:
        sample = await sub.get(timeout=5)
        count += 1
        if count % 50 == 0:
            print(f"IMU #{count}: {sample.data}; drops={sub.dropped}")


async def consume_camera(camera):
    count = 0
    while True:
        frame = await camera.frames.get(timeout=5)
        count += 1
        if count % 30 == 0:
            print(f"Frame #{frame.index}: {frame.image.shape}; drops={camera.frames.dropped}")


async def main(args):
    async with Robot(config(args)) as robot:
        async with await robot.subscribe(Topic.IMU, frequency=50) as sub:
            await robot.camera.start()
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(consume_imu(sub)),
                    group.create_task(consume_camera(robot.camera)),
                ]
                await asyncio.sleep(args.seconds)
                for task in tasks:
                    task.cancel()
            if not sub.received or not robot.camera.frames.received:
                raise RuntimeError("Both camera and IMU must deliver data")
            print(f"IMU received={sub.received}; video frames={robot.camera.frames.received}")


if __name__ == "__main__":
    cli = parser("Hardware: concurrent camera decoding and IMU; no chassis movement")
    cli.add_argument("--seconds", type=positive_seconds, default=20)
    run(main, cli.parse_args())

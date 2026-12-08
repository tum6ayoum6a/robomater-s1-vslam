"""Hardware: collect independent telemetry streams into JSONL files and report host rates."""

import asyncio
import json
import time
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path

from common import config, parser, positive_seconds, run

from robomaster_async import Robot, Topic


def serialize(sample):
    result = asdict(sample)
    result["raw_payload"] = sample.raw_payload.hex()
    return json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"


async def collect(sub, seconds, path):
    deadline = asyncio.get_running_loop().time() + seconds
    count, first, last = 0, None, None
    # Separate file per topic; slow disk never blocks the command event loop.
    with path.open("x", encoding="utf-8") as output:
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            try:
                sample = await sub.get(timeout=min(remaining, 5))
            except TimeoutError:
                if asyncio.get_running_loop().time() >= deadline:
                    break
                raise RuntimeError(f"No {sub.topic} samples for 5 seconds") from None
            await asyncio.to_thread(output.write, serialize(sample))
            count += 1
            first = sample.received_monotonic_ns if first is None else first
            last = sample.received_monotonic_ns
    if not count:
        raise RuntimeError(f"No {sub.topic} samples; subscription ACK alone is insufficient")
    rate = (count - 1) * 1e9 / (last - first) if count > 1 and last > first else None
    return dict(
        topic=str(sub.topic),
        samples_written=count,
        received=sub.received,
        dropped=sub.dropped,
        host_delivery_hz=rate,
        file=str(path),
    )


async def main(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "started_unix_ns": time.time_ns(),
        "requested_hz": args.frequency,
        "seconds": args.seconds,
        "imu_units": "DJI wire units; not converted to SI",
    }
    async with Robot(config(args)) as robot:
        metadata.update(robot_ip=robot.ip, firmware=await robot.firmware_version())
        async with AsyncExitStack() as stack:
            subscriptions = []
            for topic in args.topics:
                sub = await robot.subscribe(topic, frequency=args.frequency, capacity=500)
                await stack.enter_async_context(sub)
                subscriptions.append(sub)
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(collect(sub, args.seconds, output / f"{sub.topic}.jsonl"))
                    for sub in subscriptions
                ]
            metadata["streams"] = [task.result() for task in tasks]
    (output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    if any(stream["dropped"] for stream in metadata["streams"]):
        raise RuntimeError("Telemetry overflow: see summary.json; recording is incomplete")


if __name__ == "__main__":
    cli = parser("Hardware: record IMU/attitude/gimbal/position/ESC without chassis movement")
    cli.add_argument("--seconds", type=positive_seconds, default=15)
    cli.add_argument("--frequency", type=int, choices=(1, 5, 10, 20, 50), default=50)
    cli.add_argument(
        "--topics",
        nargs="+",
        choices=[str(t) for t in Topic],
        default=["imu", "attitude", "gimbal"],
    )
    cli.add_argument("--output", default=f"artifacts/telemetry-{time.time_ns()}")
    run(main, cli.parse_args())

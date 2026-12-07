"""Hardware: connect, prepare gimbal, print firmware/mode and stay alive briefly."""

import asyncio

from common import config, parser, positive_seconds, run

from robomaster_async import Robot


async def main(args):
    async with Robot(config(args)) as robot:
        print(f"Connected: robot={robot.ip}, PC UDP={robot.local_address}")
        print(f"Firmware: {await robot.firmware_version()}")
        print(f"Mode: {await robot.get_mode()}")
        await asyncio.sleep(args.seconds)
        if not robot.is_connected:
            raise RuntimeError("Connection lost during heartbeat check")
        print("Connection/heartbeat check passed; hardware motion must be observed separately.")


if __name__ == "__main__":
    cli = parser("Hardware: connection + CHASSIS_LEAD + gimbal zero (gimbal WILL move)")
    cli.add_argument("--seconds", type=positive_seconds, default=5)
    run(main, cli.parse_args())

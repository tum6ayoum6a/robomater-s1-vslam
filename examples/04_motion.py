"""Hardware: short, explicitly enabled chassis or gimbal movement check."""

import asyncio

from common import config, parser, run

from robomaster_async import Mode, Robot


async def main(args):
    if not args.allow_motion:
        raise RuntimeError("Motion requires --allow-motion. Read docs/HARDWARE_CHECKLIST.md first.")
    async with Robot(config(args)) as robot:
        if args.target == "chassis":
            print("Chassis: forward 0.1 m/s for 1 second, then zero speed")
            await robot.chassis.drive_for(x=0.1, duration=1)
        else:
            # Independent yaw is ignored in CHASSIS_LEAD; temporarily use FREE.
            try:
                await robot.set_mode(Mode.FREE)
                print("Gimbal: pitch=5°, yaw=10°, speed=20°/s")
                print(await robot.gimbal.moveto(pitch=5, yaw=10, speed=20))
                await asyncio.sleep(1)
            finally:
                # Restore the project's standard startup state on a healthy connection.
                if robot.is_connected:
                    await robot.prepare()
        print("Command sequence completed. Confirm actual motion/stop visually.")


if __name__ == "__main__":
    cli = parser("Hardware: deliberate low-speed motion; gimbal also centers on connect")
    cli.add_argument("--target", choices=("chassis", "gimbal"), default="chassis")
    cli.add_argument("--allow-motion", action="store_true")
    run(main, cli.parse_args())

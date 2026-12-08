"""Повернуть башню, затем вернуть Chassis Lead и центрирование."""

import asyncio

from robomaster_async import ConnectionConfig, Mode, Robot


async def main():
    config = ConnectionConfig(conn_type="sta", robot_ip="192.168.1.120")
    async with Robot(config) as robot:
        # В Chassis Lead yaw следует за шасси. Для независимого поворота нужен Free.
        await robot.set_mode(Mode.FREE)
        await robot.gimbal.moveto(pitch=5, yaw=10, speed=20)
        await asyncio.sleep(1)
        await robot.prepare()  # Chassis Lead + возврат башни в ноль.


if __name__ == "__main__":
    asyncio.run(main())

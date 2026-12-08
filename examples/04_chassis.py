"""Движение вперёд 0.1 м/с в течение секунды, затем остановка. Нужна свободная площадка."""

import asyncio

from robomaster_async import ConnectionConfig, Robot


async def main():
    config = ConnectionConfig(conn_type="sta", robot_ip="192.168.1.120")
    async with Robot(config) as robot:
        await robot.chassis.drive_for(x=0.1, duration=1)
        # drive_for сам отправляет остановку, в том числе при отмене задачи.


if __name__ == "__main__":
    asyncio.run(main())

"""Получить 100 измерений IMU. Значения в исходных единицах DJI."""

import asyncio

from robomaster_async import ConnectionConfig, Robot, Topic


async def main():
    config = ConnectionConfig(conn_type="sta", robot_ip="192.168.1.120")
    async with Robot(config) as robot:
        async with await robot.subscribe(Topic.IMU, frequency=50) as imu:
            for _ in range(100):
                sample = await imu.get(timeout=2)
                print(sample.data)


if __name__ == "__main__":
    asyncio.run(main())

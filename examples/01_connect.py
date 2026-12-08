"""Подключение через роутер. Замените IP на адрес своего робота."""

import asyncio

from robomaster_async import ConnectionConfig, Robot


async def main():
    config = ConnectionConfig(conn_type="sta", robot_ip="192.168.1.120")
    # Для подключения к Wi-Fi робота вместо роутера:
    # config = ConnectionConfig(conn_type="ap")
    async with Robot(config) as robot:
        # Chassis Lead и центрирование башни выполняются при подключении.
        print("Прошивка:", await robot.firmware_version())
        print("Режим:", await robot.get_mode())


if __name__ == "__main__":
    asyncio.run(main())

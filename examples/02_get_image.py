"""Получить один кадр с камеры и сохранить image.jpg."""

import asyncio

import cv2

from robomaster_async import ConnectionConfig, Robot


async def main():
    config = ConnectionConfig(conn_type="sta", robot_ip="192.168.1.120")
    async with Robot(config) as robot:
        await robot.camera.start()
        frame = await robot.camera.frames.get(timeout=5)
        if not cv2.imwrite("image.jpg", frame.image):
            raise OSError("Не удалось сохранить image.jpg")
        print("Кадр сохранён в image.jpg")
        # Выход из async with останавливает камеру и закрывает соединение.


if __name__ == "__main__":
    asyncio.run(main())

"""Показывать изображение с камеры. Нажмите Q для выхода."""

import asyncio

import cv2

from robomaster_async import ConnectionConfig, Robot


async def main():
    config = ConnectionConfig(conn_type="sta", robot_ip="192.168.1.120")
    try:
        async with Robot(config) as robot:
            await robot.camera.start()
            while True:
                frame = await robot.camera.frames.get(timeout=5)
                cv2.imshow("RoboMaster", frame.image)
                if cv2.waitKey(1) & 255 == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    asyncio.run(main())

# ROS 2-пакеты

- `robomaster_description`: приближённая модель EP/S1; общий генератор URDF/SDF.
- `robomaster_sim`: тестовый мир, bridge, управление и проверка физического движения.
- `robomaster_navigation`: конфигурации stella_vslam и заготовки Nav2; круговой лидар исключён.
- `external/`: зафиксированные внешние исходники stella, не коммитятся.

Сборка и запуск: [workspace README](../README.md).
Реальный ROS-драйвер `robomaster_driver` пока не реализован.

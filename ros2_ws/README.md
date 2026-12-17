# Интерактивный запуск

Камера + колёса + IMU: экспериментальная [метрическая локализация](METRIC_LOCALIZATION.md).

Инструкции с RViz, клавиатурой и целями Nav2: [INTERACTIVE.md](INTERACTIVE.md).

# RoboMaster: Gazebo Harmonic / ROS 2 Jazzy

Стенд с механум-шасси, подвижной башней, RGB-камерой, IMU и одометрией.
Python SDK в корневом `src/robomaster_async` остаётся независимым от ROS.

## Окружение

Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, системный Python 3.12.
Gazebo Classic не используется. Перед сборкой откройте shell без Python venv.

Системные зависимости (требуют настроенного apt-репозитория ROS 2):

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-robot-state-publisher \
  ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox \
  ros-jazzy-teleop-twist-keyboard ros-jazzy-libg2o \
  ros-jazzy-cv-bridge ros-jazzy-image-transport python3-vcstool \
  libopencv-dev libeigen3-dev libyaml-cpp-dev libspdlog-dev libsqlite3-dev
```

## Ограничение нагрузки

Сборка и симуляция запускаются **последовательно**, через `tools/limited_run.sh`.
Он использует systemd user cgroup для всего дерева дочерних процессов:

- максимум 2200 MiB памяти, MemoryHigh=1800 MiB;
- swap для группы запрещён;
- CPUQuota=100% — не более мощности одного ядра;
- один поток сборки, OpenMP/BLAS; software renderer ограничен двумя потоками;
- понижены приоритеты CPU и дискового I/O;
- файловая блокировка не позволяет одновременно запустить вторую тяжёлую задачу;
- запуск отклоняется при MemAvailable менее 3200 MiB.

Это лимиты на одну запущенную группу. Не запускайте несколько тяжёлых групп
одновременно: для совмещённого теста все компоненты должны работать под одним
ограничителем. Низкая скорость симуляции допустима; проверка движения должна
ориентироваться на симуляционное время. При исчерпании cgroup-памяти задача
может быть завершена OOM-killer этой группы.

Ограничитель требует Linux/systemd и доступной user session. Не заменяйте его
неограниченным запуском, если systemd сообщает об ошибке. Логи сохраняйте в
`artifacts/` репозитория: `/tmp` может очищаться при перезагрузке.

## Сборка своих пакетов

Из корня репозитория:

```bash
./ros2_ws/tools/build.sh
```

## Симуляция

```bash
./ros2_ws/tools/run_sim.sh software_rendering:=true
```

По умолчанию сервер без GUI. Для окна добавьте `gui:=true`, учитывая дополнительную
нагрузку. Используется Ogre fallback: Ogre2 в среде разработки вызывал сбой
при обнаружении недоступного NVIDIA-драйвера. Программный режим требует рабочего
X11 DISPLAY с OpenGL/llvmpipe; отсутствие GUI не означает отсутствие этой зависимости.
Стенд не включает GPU-ускорение автоматически.

В другом терминале из корня репозитория:

```bash
source ros2_ws/tools/env.sh
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

Для бокового движения используйте клавиши со Shift в teleop_twist_keyboard.
Если команды не приходят 0.3 секунды wall-clock, контроллер отправляет ноль.
Начальное состояние башни: Chassis Lead, yaw/pitch=0. В симуляции это удержание
углов относительно шасси, не полная имитация стабилизатора DJI.

Команды башни (радианы):

```bash
ros2 topic pub --once /robot/mode std_msgs/msg/String '{data: free}'
ros2 topic pub --once /gimbal/command geometry_msgs/msg/Vector3 '{y: 0.1, z: 0.3}'
ros2 topic pub --once /gimbal/recenter std_msgs/msg/Empty '{}'
ros2 topic pub --once /robot/mode std_msgs/msg/String '{data: chassis_lead}'
```

Gimbal Lead и стрельба в первой симуляции не реализованы.

## Проверка модели

При уже работающем сервере:

```bash
source ros2_ws/tools/env.sh
ros2 run robomaster_sim check_sim.py --output artifacts/simulation
```

Проверяются реальные перемещения модели по ground truth: вперёд, вбок, вращение;
остановка watchdog, поворот/центрирование башни, RGB, CameraInfo, IMU, ToF и TF.
Результат — `report.json` и `camera.png`. Ground truth используется только тестом.
Сценарий сам двигает виртуального робота; не запускайте его вместе с teleop/Nav2.

## stella_vslam

Фильтрация карты и экспорт PLY: [LANDMARK_FILTER.md](LANDMARK_FILTER.md).

Для совместного запуска с RViz, маской дула и автоматическим выбором OpenGL GPU используйте `./ros2_ws/tools/run_demo.sh vslam:=true gui:=false`. Подробности: [INTERACTIVE.md](INTERACTIVE.md).

Внешние исходники скачиваются отдельно, без копирования в наши пакеты:

```bash
mkdir -p ros2_ws/src/external
vcs import ros2_ws/src/external < ros2_ws/dependencies.repos
git -C ros2_ws/src/external/stella_vslam submodule update --init --recursive
git -C ros2_ws/src/external/stella_vslam_ros submodule update --init --recursive
./ros2_ws/tools/build_stella.sh
mkdir -p ros2_ws/assets
curl --fail -L https://raw.githubusercontent.com/stella-cv/FBoW_orb_vocab/main/orb_vocab.fbow \
  -o ros2_ws/assets/orb_vocab.fbow
```

Ревизии исходников зафиксированы в `dependencies.repos`. Jazzy-патчи в `patches/`
применяются идемпотентно. Системный OpenCV 4.6 используется и для core, и для ROS
wrapper, чтобы не смешивать ABI с OpenCV из `/usr/local`.

При работающей симуляции запуск SLAM:

```bash
source ros2_ws/tools/env.sh
ros2 launch robomaster_navigation stella.launch.py vocab:="$PWD/ros2_ws/assets/orb_vocab.fbow"
```

Этот низкоуровневый запуск добавляет нагрузку к уже работающему Gazebo. Для
совмещённой проверки используйте один общий cgroup, а не два ограничителя.
`/visual_slam/camera_pose` публикует оценку в `visual_map` с монокулярным масштабом.
Публикация TF map→odom отключена. Эта оценка не подменяет метрическую локализацию Nav2.
Для инициализации необходимо поступательное движение камеры, не один поворот.

## Препятствия: ToF без кругового лидара

Круговой виртуальный лидар удалён из модели и ROS bridge. Вместо него над камерой установлен направленный ToF, возвращающий одну дальность `/tof/range`. Его данные не участвуют в stella. Подробности и ограничения: [TOF.md](TOF.md).

Lidar-навигация удалена. Экспериментальный `navigation:=true` подключает occupancy grid по камере, защитную остановку по ToF и Nav2 для ранее обследованной области. Автономное исследование неизвестной комнаты не реализовано. См. [SENSOR_NAVIGATION.md](SENSOR_NAVIGATION.md).

## Интерфейсы

| Топик | Тип / смысл |
|---|---|
| `/cmd_vel` | Twist, vx/vy м/с, wz рад/с |
| `/camera/image_raw`, `/camera/camera_info` | RGB 640×480, 15 Hz в симуляционном времени |
| `/imu/data` | Imu, 100 Hz; frame base_link |
| `/odom`, `/wheel/odometry` | Кинематическая одометрия колёс |
| `/joint_states` | Колёса и башня |
| `/ground_truth/odom` | Только эталон физического движка |
| `/tof/range` | sensor_msgs/Range: одна дальность ToF, конус 20° |
| `/gimbal/command` | Vector3: y=pitch, z=yaw, радианы |
| `/robot/mode` | String: free / chassis_lead |

Gazebo публикует `/clock`; узлы симуляции используют use_sim_time.
robot_state_publisher отвечает за TF сочленений, MecanumDrive — за odom→base_link.

## Ограничения

- Геометрия и инерции приблизительные, не заводская CAD-модель EP.
- Контакты колёс — сферы с анизотропным трением, как в примере Gazebo MecanumDrive;
  отдельная динамика роликов не моделируется.
- URDF и SDF генерируются из общей геометрии в
  `src/robomaster_description/tools/generate_model.py`.
- RGB-карта stella не преобразуется автоматически в occupancy grid.
- Нет переноса масштаба монокулярного SLAM в метры или готового ROS-драйвера EP.
- Прохождение теста виртуальной платформой не доказывает аппаратную совместимость.

Результаты конкретных запусков фиксируются отдельно после выполнения тестов.

## Автоматические проверки под общим лимитом

Предпочтительный способ: скрипт сам поднимает необходимые процессы, проводит
проверку и останавливает всё дерево после успеха/ошибки. Закройте ранее запущенный
сервер. Выполняйте по одной команде за раз из корня репозитория:

```bash
./ros2_ws/tools/check.sh sensors
./ros2_ws/tools/check.sh stella
```

Не запускайте их параллельно. В каждом случае Gazebo и все ROS-процессы находятся
в одном cgroup с общим лимитом 2200 MiB и CPUQuota=100%. Имена транспорта Gazebo
изолированы; используется ROS_DOMAIN_ID=61. Результаты и stdout/stderr находятся
в `artifacts/check-<режим>/`. Скрипт не запускает сборку автоматически.

`stella` проверяет появление и изменение визуальной позы после движения; это
smoke-test трекинга, не измерение точности или отсутствия дрейфа.
`navigation` отключён: круговой виртуальный лидар удалён.

Карта препятствий и навигация по обследованной области без лидара: [SENSOR_NAVIGATION.md](SENSOR_NAVIGATION.md).

Аппаратный рендеринг и план переноса frontend SLAM на GPU: [GPU_ACCELERATION.md](GPU_ACCELERATION.md).

Согласование курса с IMU, проверка смещения ориентиров и автоматическое ожидание стабильной карты: [IMU_MAP_STABILITY.md](IMU_MAP_STABILITY.md).

Карта свободного пола впереди робота по RGB/stella и относительной глубине, запуск RViz и Nav2: [CAMERA_MAPPING.md](CAMERA_MAPPING.md).

# Архитектура, протокол и границы совместимости

## Источники

Использован официальный репозиторий
[dji-sdk/RoboMaster-SDK](https://github.com/dji-sdk/RoboMaster-SDK), revision
`ff6646e115ab125af3207a4ed3df42cc76c795b2`.

| Исходник DJI | Что использовано |
|---|---|
| [protocol.py](https://github.com/dji-sdk/RoboMaster-SDK/blob/ff6646e115ab125af3207a4ed3df42cc76c795b2/src/robomaster/protocol.py) | V1 frame, cmdset/cmdid, layouts команд и ответов |
| [algo.py](https://github.com/dji-sdk/RoboMaster-SDK/blob/ff6646e115ab125af3207a4ed3df42cc76c795b2/src/robomaster/algo.py) | CRC8/CRC16, начальные значения и полиномы |
| [conn.py](https://github.com/dji-sdk/RoboMaster-SDK/blob/ff6646e115ab125af3207a4ed3df42cc76c795b2/src/robomaster/conn.py) | AP/STA route handshake, discovery |
| [robot.py](https://github.com/dji-sdk/RoboMaster-SDK/blob/ff6646e115ab125af3207a4ed3df42cc76c795b2/src/robomaster/robot.py) | SDK enable, heartbeat, смена режимов, product version |
| [dds.py](https://github.com/dji-sdk/RoboMaster-SDK/blob/ff6646e115ab125af3207a4ed3df42cc76c795b2/src/robomaster/dds.py) | UID topic и создание/удаление подписок |
| [chassis.py](https://github.com/dji-sdk/RoboMaster-SDK/blob/ff6646e115ab125af3207a4ed3df42cc76c795b2/src/robomaster/chassis.py) | Payload скорости и телеметрии шасси/IMU/ESC |
| [gimbal.py](https://github.com/dji-sdk/RoboMaster-SDK/blob/ff6646e115ab125af3207a4ed3df42cc76c795b2/src/robomaster/gimbal.py) | Центрирование, углы, координатный режим |
| [camera.py](https://github.com/dji-sdk/RoboMaster-SDK/blob/ff6646e115ab125af3207a4ed3df42cc76c795b2/src/robomaster/camera.py) | Media SDK enable, video enable, resolution |
| [battery.py](https://github.com/dji-sdk/RoboMaster-SDK/blob/ff6646e115ab125af3207a4ed3df42cc76c795b2/src/robomaster/battery.py) | Заряд из battery topic |

Основная документация DJI:
[RoboMaster Developer Guide](https://robomaster-dev.readthedocs.io/en/latest/).
Исходники используются как reference, а не импортируются при запуске библиотеки.
Лицензия DJI — Apache-2.0; attribution сохранён в NOTICE.

## Почему бинарный протокол, а не plaintext

Plaintext проще: отдельный TCP-канал и строки с `;`, например:

```text
command;
robot mode free;
gimbal recenter;
robot mode chassis_lead;
stream on;
```

Однако опубликованный plaintext API не содержит шестиканальную IMU-подписку,
аналогичную `chassis.sub_imu()`. В нём также нет того же механизма action ID /
terminal push, который использует бинарный Python SDK для движения башни.

Поэтому первая версия использует один бинарный протокол для команд и телеметрии.
Одновременно держать независимые plaintext и binary сессии как обходное решение
мы не пробовали и не считаем проверенной схемой. Добавление plaintext-backend
позже возможно, но не должно выдавать ориентацию за ускорения/угловые скорости.

Документация plaintext:
[protocol_api.rst](https://github.com/dji-sdk/RoboMaster-SDK/blob/ff6646e115ab125af3207a4ed3df42cc76c795b2/docs/source/text_sdk/protocol_api.rst).

## Модули проекта

```text
robomaster_async/
  wire.py        V1-пакеты и CRC, без сети
  transport.py   asyncio UDP, request/ACK, корреляция, тайм-ауты
  discovery.py   необязательный broadcast STA
  robot.py       AP/STA handshake, сессия, heartbeat, режимы, chassis/gimbal/DDS
  telemetry.py   неизменяемые модели и декодирование topic
  streams.py     ограниченные single-consumer потоки
  video.py       media control, TCP H.264, необязательный PyAV
  errors.py      публичные исключения
```

Модули `wire/telemetry` можно проверять без сети. Основной пакет не импортирует
NumPy, PyAV или OpenCV до фактического запуска соответствующего видеорежима.

## Порядок подключения

1. Определить адрес робота: явный IP, AP-default или legacy broadcast STA.
2. Определить IPv4 ПК по маршруту ОС либо использовать заданный local_ip.
3. Открыть UDP-клиент команд на свободном локальном порту диапазона DJI.
4. Через отдельный UDP endpoint отправить `ProtoSetSdkConnection` на порт 30030:
   host=201, connection=0 для AP / 1 для STA, protocol=0 для UDP,
   IP и порт командного клиента.
5. Проверить retcode и route state. State=1 означает busy. State=2 может
   содержать адрес ПК, выбранный роботом; несовпадение с локальным bind считается
   ошибкой и требует явного правильного local_ip.
6. Включить SDK (`3f/d1`), запустить heartbeat (`3f/d5`).
7. Сбросить DDS-node и добавить node SDK host=201.
8. По умолчанию включить FREE, выполнить recenter и дождаться terminal success.
   Затем включить Chassis Lead и проверить прочитанный режим. При ошибке
   центрирования Chassis Lead не включается.

Первый клиент не открывает FTP, не сканирует все модули EP и не включает vision,
потому что это не требуется нашим базовым задачам. Эти отличия от полной
инициализации DJI должны быть проверены на конкретной прошивке.

## V1 framing

```text
55 | length_low | version+length_high | CRC8
sender | receiver | sequence_le16 | attributes | cmdset | cmdid
payload ... | CRC16_le
```

- Общий overhead: 13 байт, максимальная длина 1023 байта.
- SDK host: `9 + 6*32 = 201`; robot host=9; chassis=195; gimbal=4; camera=1.
- Product version запрашивается у host `8 + 1*32 = 40`.
- Header CRC8: reflected polynomial `0x8c`, initial `0x77`.
- Frame CRC16: reflected polynomial `0x8408`, initial `0x3692`.
- Входящий датаграмм может содержать несколько полных пакетов.
- Между независимыми UDP-датаграммами обрезанные пакеты не склеиваются.
- Повреждённые CRC/длины отбрасываются; в DEBUG видны валидные payload в hex.

## ACK и выполнение действий

Ключ ожидания ACK: `(sender, sequence, cmdset, cmdid)`. Ответ дополнительно должен
быть адресован SDK host. Future регистрируется до отправки, удаляется после
ответа/тайм-аута/отмены. UDP endpoint connected к конкретному remote, поэтому ОС
фильтрует источники другого UDP endpoint.

Сетевое ожидание не блокирует event loop: вместо `threading.Event.wait()`
используются Future и `asyncio.timeout`. Это сохраняет необходимость ответа,
но позволяет принимать видео и IMU одновременно.

Для действия башни нужны два этапа:

1. ACK: retcode=0 и acceptance=0 (старт принято), 1 (отклонено) или 2 (уже завершено).
2. Push `3f/b1` с action ID и состоянием. Успех только при terminal state=1;
   state=2 — ошибка. Percent=100 сам по себе не означает успех.

Ожидание push регистрируется **до** отправки команды, чтобы не потерять быстрый
результат. ACK и push могут прийти в разном порядке.
После timeout/отмены неизвестен исход физической операции; библиотека запрещает
повторную позиционную команду башне в этой сессии. Автоматических retry нет.

## Используемые команды

| Назначение | Target | cmdset/cmdid |
|---|---:|---|
| SDK route | 9 | 3f/d4 |
| SDK enable | 9 | 3f/d1 |
| Heartbeat | 9 | 3f/d5 |
| Set/Get mode | 9 | 3f/46, 3f/47 |
| Product version | 40 | 00/4f |
| Chassis speed | 195 | 3f/21, без ACK |
| Gimbal recenter | 4 | 3f/b2 |
| Gimbal moveto | 4 | 3f/b0 |
| Gimbal action push | 4 | 3f/b1 |
| Gimbal zero speed | 4 | 04/0c, без ACK |
| DDS reset/add node | 9 | 48/02, 48/01 |
| DDS add/delete topic | 9 | 48/03, 48/04 |
| DDS periodic push | От робота | 48/08 |
| Media/video control | 1 | 3f/d2 |

## Телеметрия и время

Каждый topic имеет отдельный message ID и bounded stream. ID не переиспользуются
внутри сессии. Закрытие подписки отправляет delete, закрытие клиента сбрасывает node.
Флаги timestamp/stop_when_disconnect сохраняются как в исходном SDK DJI (нулевые);
мы не предполагаем недокументированные поля аппаратного timestamp.

Данные IMU сохраняются как float32 без масштабирования/округления. Это не обещание
сырого измерения до фильтрации контроллера. Угол башни int16 преобразуется /10.
Поле position.z оставлено raw из-за неоднозначности документации и SDK.

Clock `monotonic_ns` подходит для локальных интервалов; `time_ns` помогает сопоставить
логи, но wall clock может корректироваться NTP. Не вычитать Unix timestamp из
monotonic timestamp, не использовать ни один из них как время экспозиции.

## Видео и задержка

Клиент сначала включает media SDK, затем video, затем открывает TCP 40921.
Границы TCP не совпадают с NAL/frame: PyAV parser получает последовательные chunks.
Декодер и BGR conversion выполняются в worker thread, последовательно.

Очередь готовых кадров по умолчанию 2 элемента. Она ограничивает только накопление
**после декодирования**. Если декодер медленнее сети, может расти upstream TCP-buffer;
маленькая очередь сама по себе не гарантирует фиксированную end-to-end задержку.
Для первого прогона измерьте FPS и визуальную задержку; при необходимости снизьте
resolution. В перспективе можно вынести декодер в процесс/NVDEC без изменения
командного протокола.

В raw-режиме очередь 128 chunks. Полнота записи проверяется счётчиком `dropped`;
при перегрузке пример сообщает об ошибке. Это не система гарантированного хранения.
Одновременное decode+raw capture в одной Camera сейчас не реализовано.

## Что проверяется автоматически

- Golden-пакеты в `tests/golden_packets.json` сформированы именно указанной revision
  официального SDK DJI с фиксированным seq=10001. Тесты сравнивают framing/CRC и payload.
- Loopback-имитатор проверяет AP/STA route, startup, ACK correlation, terminal actions,
  heartbeat, отмену движения, подписки, TCP raw video и cleanup.
- Отдельный необязательный тест генерирует H.264 через PyAV и декодирует его в новой
  библиотеке при произвольном разбиении на TCP-фрагменты.

Имитатор использует тот же wire parser, поэтому golden fixtures особенно важны:
успех двух одинаково ошибочных собственных реализаций не доказал бы совместимость.
Однако и fixtures не доказывают порядок, тайминги и особенности конкретной прошивки.
Полный план аппаратной проверки находится в [HARDWARE_CHECKLIST.md](HARDWARE_CHECKLIST.md).

## Следующий слой проекта

Библиотека сознательно не выбирает VSLAM-пакет и не включает ROS 2.
Будущий адаптер должен решить:

1. Проверенные единицы IMU, направления осей, gravity и covariance.
2. Временную модель сети/камеры/IMU и синхронизацию.
3. Калибровку intrinsics/distortion и преобразований camera ↔ gimbal ↔ chassis/IMU.
4. Учёт стабилизации/движения башни даже в Chassis Lead.
5. Выбор потерь кадров, передачи данных между процессами и CPU/GPU decoder.
6. ROS frame_id, QoS и преобразование в sensor_msgs/Imu/Image.

Так SDK связи останется независимым от алгоритма локализации.

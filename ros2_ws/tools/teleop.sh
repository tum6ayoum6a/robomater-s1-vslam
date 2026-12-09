#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")/.."
source tools/env.sh
exec ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args \
  -p speed:=0.15 -p turn:=0.4 -p repeat_rate:=10.0 -p key_timeout:=0.2

#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")/.."
source tools/env.sh
exec tools/limited_run.sh ros2 launch robomaster_sim sim.launch.py "$@"

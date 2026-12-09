#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")/.."
source tools/env.sh
exec tools/limited_run.sh colcon build --symlink-install --executor sequential \
  --base-paths src/robomaster_description src/robomaster_sim src/robomaster_navigation \
  --event-handlers console_direct+

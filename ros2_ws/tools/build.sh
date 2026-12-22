#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")/.."
source tools/env.sh
export ROBOMASTER_RESOURCE_PROFILE=build
exec tools/limited_run.sh colcon build --symlink-install --executor sequential \
  --base-paths src/robomaster_description src/robomaster_sim src/robomaster_navigation \
  --event-handlers console_direct+

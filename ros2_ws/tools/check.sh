#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")/.."
source tools/env.sh
if [[ "${1:-sensors}" == camera-navigation ]]; then
  sha256sum --check assets.sha256
  /usr/bin/python3 tools/setup_camera_map.py
  export ROS_DOMAIN_ID=66 ROBOMASTER_RESOURCE_PROFILE=interactive ROBOMASTER_MIN_AVAILABLE_MIB=3500
  cd "$ros_workspace_root/.."
  exec "$ros_workspace_root/tools/limited_run.sh" /usr/bin/python3 "$ros_workspace_root/tools/render_exec.py" --mode auto -- /usr/bin/python3 "$ros_workspace_root/tools/check_camera_navigation.py"
fi
if [[ "${1:-sensors}" == stability ]]; then
  sha256sum --check assets.sha256
  export ROS_DOMAIN_ID=66 ROBOMASTER_RESOURCE_PROFILE=interactive ROBOMASTER_MIN_AVAILABLE_MIB=3500
  cd "$ros_workspace_root/.."
  exec "$ros_workspace_root/tools/limited_run.sh" /usr/bin/python3 "$ros_workspace_root/tools/render_exec.py" --mode auto -- /usr/bin/python3 "$ros_workspace_root/tools/check_map_stability.py"
fi
if [[ "${1:-sensors}" == navigation ]]; then
  sha256sum --check assets.sha256
  export ROS_DOMAIN_ID=65 ROBOMASTER_RESOURCE_PROFILE=interactive ROBOMASTER_MIN_AVAILABLE_MIB=3500
  cd "$ros_workspace_root/.."
  exec "$ros_workspace_root/tools/limited_run.sh" /usr/bin/python3 "$ros_workspace_root/tools/check_gazebo_navigation.py"
fi
if [[ "${1:-sensors}" == stella ]]; then
  sha256sum --check assets.sha256
fi
exec tools/limited_run.sh /usr/bin/python3 tools/run_checks.py "${1:-sensors}"

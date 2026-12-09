#!/usr/bin/env bash
# Source from a shell using the system Python matching ROS 2 Jazzy.
ros_workspace_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source /opt/ros/jazzy/setup.bash
if [[ -f "$ros_workspace_root/install/setup.bash" ]]; then
  source "$ros_workspace_root/install/setup.bash"
fi
if [[ -d "$ros_workspace_root/vendor/opt/ros/jazzy" ]]; then
  export CMAKE_PREFIX_PATH="$ros_workspace_root/vendor/opt/ros/jazzy:${CMAKE_PREFIX_PATH:-}"
  export LD_LIBRARY_PATH="$ros_workspace_root/vendor/opt/ros/jazzy/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi
export ROS_LOG_DIR="$ros_workspace_root/../artifacts/ros_logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2

if [[ -d "$ros_workspace_root/install/fbow_vendor/lib" ]]; then
  export LD_LIBRARY_PATH="$ros_workspace_root/install/fbow_vendor/lib:${LD_LIBRARY_PATH:-}"
fi

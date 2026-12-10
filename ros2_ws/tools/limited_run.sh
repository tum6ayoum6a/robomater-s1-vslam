#!/usr/bin/env bash
# Linux/systemd user cgroup: limits apply to the entire command and its children.
set -euo pipefail
if (($# == 0)); then
  echo "Usage: $0 command [args...]" >&2
  exit 2
fi
available_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
if ((available_kb < 3200 * 1024)); then
  echo "Not starting: less than 3200 MiB RAM available. Close other applications first." >&2
  exit 1
fi
if [[ "${ROBOMASTER_RESOURCE_PROFILE:-batch}" == "interactive" ]]; then
  resource_min_available=${ROBOMASTER_MIN_AVAILABLE_MIB:-6400}
  if [[ ! "$resource_min_available" =~ ^[0-9]+$ ]]; then
    echo "Invalid ROBOMASTER_MIN_AVAILABLE_MIB" >&2
    exit 2
  fi
  if ((available_kb < resource_min_available * 1024)); then
    echo "Not starting interactive stack: available $((available_kb / 1024)) MiB RAM, required ${resource_min_available} MiB. Close other applications or stop an existing demo." >&2
    exit 1
  fi
fi
export CMAKE_BUILD_PARALLEL_LEVEL=1 MAKEFLAGS=-j1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
resource_cpu=100%
resource_high=1800M
resource_tasks=192
resource_max=2200M
if [[ "${ROBOMASTER_RESOURCE_PROFILE:-batch}" == "interactive" ]]; then
  resource_cpu=400%
  resource_high=5632M
  resource_max=6144M
  resource_tasks=512
fi
# Hold the lock in this shell so conflicts produce an actionable message.
exec 9>"/tmp/robomaster-resource-${UID}.lock"
if ! flock --nonblock 9; then
  echo "RoboMaster: другой стенд или сборка уже работает. Остановите его через Ctrl+C в терминале запуска." >&2
  echo "Если это оставшийся demo: ./ros2_ws/tools/stop_demo.sh" >&2
  exit 75
fi
# A timed-out stop can leave the previous transient scope in failed state.
# We already hold the exclusive project lock; clear only our failed unit.
if systemctl --user is-failed --quiet "robomaster-limited-${UID}.scope" 2>/dev/null; then
  systemctl --user reset-failed "robomaster-limited-${UID}.scope"
fi
exec systemd-run --user --scope --unit="robomaster-limited-${UID}" \
  -p MemoryHigh="$resource_high" -p MemoryMax="$resource_max" -p MemorySwapMax=0 \
  -p CPUQuota="$resource_cpu" -p TasksMax="$resource_tasks" \
  nice -n 10 ionice -c 3 "$@"

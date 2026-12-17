#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")/.."
source tools/env.sh
# Prefer different physical cores before adding SMT siblings; cap at seven CPU threads.
read -r demo_cpu < <(python3 - <<'PYCPU'
import os
from pathlib import Path

allowed = sorted(os.sched_getaffinity(0))
first, siblings, seen = [], [], set()
for cpu in allowed:
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    try:
        core = (int((topology / "physical_package_id").read_text()),
                int((topology / "core_id").read_text()))
    except (OSError, ValueError):
        core = (0, cpu)
    if core in seen:
        siblings.append(cpu)
    else:
        seen.add(core)
        first.append(cpu)
print(",".join(map(str, (first + siblings)[:7])))
PYCPU
)
demo_rendering=auto
demo_args=()
demo_vslam=false
demo_bootstrap=false
for demo_arg in "$@"; do
  case "$demo_arg" in
    rendering:=*) demo_rendering=${demo_arg#rendering:=} ;;
    software_rendering:=true) demo_rendering=software ;;
    software_rendering:=false) demo_rendering=gpu ;;
    navigation:=true)
      demo_vslam=true; demo_args+=("$demo_arg" "metric:=true" "vslam:=true") ;;
    bootstrap:=true) demo_bootstrap=true; demo_vslam=true; demo_args+=("$demo_arg" "metric:=true" "vslam:=true") ;;
    metric:=true) demo_vslam=true; demo_args+=("$demo_arg" "vslam:=true") ;;
    vslam:=true) demo_vslam=true; demo_args+=("$demo_arg") ;;
    *) demo_args+=("$demo_arg") ;;
  esac
done
set -- "${demo_args[@]}"
demo_navigation=false
demo_camera_map=true
for demo_arg in "$@"; do
  case "$demo_arg" in
    navigation:=*) demo_navigation=${demo_arg#navigation:=} ;;
    camera_map:=*) demo_camera_map=${demo_arg#camera_map:=} ;;
  esac
done
if [[ "${demo_navigation,,}" == true && "${demo_camera_map,,}" == true ]]; then
  /usr/bin/python3 "$ros_workspace_root/tools/setup_camera_map.py"
fi
if [[ "$demo_vslam" == true ]]; then
  if [[ ! -f assets/orb_vocab.fbow ]]; then
    echo "Missing assets/orb_vocab.fbow; see ros2_ws/README.md" >&2
    exit 1
  fi
  sha256sum --check assets.sha256
  set -- "vocab:=$PWD/assets/orb_vocab.fbow" "$@"
fi
demo_gui=false
for demo_arg in "$@"; do
  case "$demo_arg" in
    gui:=*) demo_gui=${demo_arg#gui:=} ;;
  esac
done
export ROBOMASTER_RESOURCE_PROFILE=interactive
if [[ "${demo_gui,,}" == "true" || "$demo_gui" == "1" ]]; then
  export ROBOMASTER_MIN_AVAILABLE_MIB=6400
else
  export ROBOMASTER_MIN_AVAILABLE_MIB=3500
fi
if [[ "$demo_bootstrap" == true ]]; then
  echo "Automatic Gazebo startup motion enabled; do not run teleop until bootstrap finishes." >&2
fi
cd "$ros_workspace_root/.."
exec /usr/bin/python3 "$ros_workspace_root/tools/render_exec.py" --mode "$demo_rendering" -- "$ros_workspace_root/tools/limited_run.sh" taskset -c "$demo_cpu" ros2 launch robomaster_navigation demo.launch.py "$@"

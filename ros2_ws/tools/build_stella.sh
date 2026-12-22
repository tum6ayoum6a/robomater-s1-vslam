#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")/.."
source tools/env.sh
for repository in stella_vslam stella_vslam_ros; do
  patch_file="$ros_workspace_root/patches/$repository-jazzy.patch"
  if git -C "src/external/$repository" apply --check "$patch_file" 2>/dev/null; then
    git -C "src/external/$repository" apply "$patch_file"
  elif ! git -C "src/external/$repository" apply --reverse --check "$patch_file" 2>/dev/null; then
    echo "Unexpected source version in $repository; refusing to patch." >&2
    exit 1
  fi
done
export ROBOMASTER_RESOURCE_PROFILE=build
exec tools/limited_run.sh bash tools/build_stella_inner.sh

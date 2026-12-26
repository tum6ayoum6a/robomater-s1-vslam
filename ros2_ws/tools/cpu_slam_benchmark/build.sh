#!/usr/bin/env bash
# Build only benchmark-local dependencies. Does not install system packages.
set -eo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
WORK="$ROOT/artifacts/cpu-slam-benchmark"
JOBS=${ROBOMASTER_BUILD_JOBS:-2}
mkdir -p "$WORK/vendor" "$WORK/build"
if [[ ! -d "$WORK/vendor/ORB_SLAM3/.git" ]]; then
  git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$WORK/vendor/ORB_SLAM3"
fi
git -C "$WORK/vendor/ORB_SLAM3" checkout 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
if [[ ! -d "$WORK/vendor/Pangolin/.git" ]]; then
  git clone --depth 1 --branch v0.6 https://github.com/stevenlovegrove/Pangolin.git "$WORK/vendor/Pangolin"
fi
git -C "$WORK/vendor/Pangolin" checkout v0.6
cmake -S "$WORK/vendor/Pangolin" -B "$WORK/build/pangolin06" \
  -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_FLAGS=-include cstdint' \
  -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_PANGOLIN_VIDEO=OFF
cmake --build "$WORK/build/pangolin06" --parallel "$JOBS"
cmake -S "$WORK/vendor/ORB_SLAM3/Thirdparty/DBoW2" -B "$WORK/build/dbow2" \
  -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4
cmake --build "$WORK/build/dbow2" --parallel "$JOBS"
cmake -S "$WORK/vendor/ORB_SLAM3" -B "$WORK/build/orb3" \
  -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
  -DPangolin_DIR="$WORK/build/pangolin06/src"
# Explicit dependency target is essential: upstream also links g2o by filename.
# Build inside ORB's CMake tree to retain its C++11/Eigen allocation ABI.
cmake --build "$WORK/build/orb3" --target g2o --parallel "$JOBS"
cmake --build "$WORK/build/orb3" --target ORB_SLAM3 --parallel "$JOBS"
if [[ ! -f "$WORK/vendor/ORB_SLAM3/Vocabulary/ORBvoc.txt" ]]; then
  tar -xf "$WORK/vendor/ORB_SLAM3/Vocabulary/ORBvoc.txt.tar.gz" -C "$WORK/vendor/ORB_SLAM3/Vocabulary"
fi
source "$ROOT/ros2_ws/tools/env.sh"
cmake -S "$ROOT/ros2_ws/tools/cpu_slam_benchmark" -B "$WORK/build/runner" \
  -DCMAKE_PREFIX_PATH="$ROOT/ros2_ws/install/stella_vslam;$ROOT/ros2_ws/install/fbow_vendor;$ROOT/ros2_ws/vendor/opt/ros/jazzy" \
  -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
  -Dfbow_DIR="$ROOT/ros2_ws/install/fbow_vendor/share/cmake/fbow" \
  -DORB_SOURCE="$WORK/vendor/ORB_SLAM3" -DPangolin_DIR="$WORK/build/pangolin06/src"
cmake --build "$WORK/build/runner" --parallel 1

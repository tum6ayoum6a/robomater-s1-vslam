#!/usr/bin/env bash
# Invoked only under limited_run.sh by build_stella.sh.
set -e
cmake -S src/external/stella_vslam/3rd/FBoW -B build/fbow_vendor \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/install/fbow_vendor" \
  -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
  -DCMAKE_IGNORE_PREFIX_PATH=/usr/local -DBUILD_UTILS=OFF -DBUILD_TESTS=OFF
cmake --build build/fbow_vendor --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-1}"
cmake --install build/fbow_vendor
exec colcon build --symlink-install --executor sequential --cmake-force-configure \
  --base-paths src/external/stella_vslam src/external/stella_vslam_ros \
  --cmake-args -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG' \
  -DUSE_ARUCO=OFF -DUSE_CCACHE=OFF -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
  -Dfbow_DIR="$PWD/install/fbow_vendor/share/cmake/fbow" -DCMAKE_IGNORE_PREFIX_PATH=/usr/local \
  --event-handlers console_direct+

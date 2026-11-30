#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for package in human_follower_ros mcu_hardware; do
    cmake -S "$package" -B "build/$package" \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_INSTALL_PREFIX="$PWD/install" \
        -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DAMENT_CMAKE_SYMLINK_INSTALL=ON \
        -DPython3_EXECUTABLE="$(command -v python)"
    cmake --build "build/$package" --parallel 2
    cmake --install "build/$package"
done
ctest --test-dir build/mcu_hardware --output-on-failure -R '^mcu_plugin_preview$'

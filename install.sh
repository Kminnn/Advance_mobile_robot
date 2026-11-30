#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.pixi/bin:$PATH"
if ! command -v pixi >/dev/null; then
    installer=$(mktemp)
    trap 'rm -f "$installer"' EXIT
    curl --retry 2 --connect-timeout 10 -fsSL https://pixi.sh/install.sh -o "$installer"
    PIXI_NO_PATH_UPDATE=1 bash "$installer"
fi
pixi install
pixi run build-control
pixi run ros2 pkg prefix realsense2_camera
pixi run python face_follow_node.py --check
pixi run ros2 launch ./follow.launch.py --show-args >/dev/null
pixi run ros2 run human_follower_ros human_follow_node.py --help >/dev/null
pixi run ros2 launch human_follower_ros human_follow.launch.py --show-args >/dev/null

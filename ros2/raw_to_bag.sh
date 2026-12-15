#!/usr/bin/env bash
# Convert a launch_3dgs.py --raw-log recording: ros2/raw_to_bag.sh RAW_DIR BAG_DIR [--depth]
# Uses Isaac's bundled rclpy only to serialize messages; run it from a shell with no ROS sourced.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/ros_env.sh"
exec uv run --no-sync --with rosbags==0.11.11 python "$HERE/../raw_to_bag.py" "$@"

#!/usr/bin/env bash
# Unattended data collection: record a session bag while the dig expert works through random episodes.
#   ros2/collect.sh ~/GitHub/ros-excavator/bags/sand-001 --episodes 20 [--expert 10] [more launch_3dgs.py arguments]
# Run from a shell with no ROS sourced: the recorder gets the system ROS in its own subshell, Isaac its bundled one.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HARNESS="${ROS_EXCAVATOR:-$HOME/GitHub/ros-excavator}"
PROFILE="${PROFILE:-$HARNESS/profiles/kaivuri_ir.json}"
OUT="$1"; shift
mkdir -p -- "$(dirname -- "$OUT")"
SETUP="$(ls /opt/ros/*/setup.bash | head -1)"
( set +u; source "$SETUP"; export RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA
  exec "$HARNESS/record.py" "$PROFILE" "$OUT" --sim > "$OUT.log" 2>&1 ) &
RECORDER=$!
# TERM, not INT: a background job of a script starts with SIGINT ignored, and the recorder leaves it so.
trap 'kill -TERM $RECORDER 2>/dev/null; wait $RECORDER 2>/dev/null' EXIT
"$HERE/run_latest.sh" --mode gamepad --headless --ros-cameras --expert 10 "$@"

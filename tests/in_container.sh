#!/usr/bin/env bash
# Build the ROS workspace in the arm-ros container and run a command there. No arm is reachable from it (bridge network,
# no ports). Usage:
#   tests/in_container.sh                                 # all tests that need ROS: tests/system + colcon test
#   tests/in_container.sh 'python3 -m pytest -q tests/system/test_window_source.py'
# Works from any git worktree. The build goes to /tmp in the container, so ros_ws/build and install stay untouched.
# At most ARM_ROS_SLOTS (default 3) containers run at once on this machine: each one with MoveIt needs ~1 GB.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -le 1 ] || { echo "quote the command: $0 '<command>'" >&2; exit 2; }     # otherwise only its first word would run
image="${ARM_ROS_IMAGE:-ghcr.io/hobiti4/arm-ros:jazzy}"
cmd="${1:-python3 -m pytest -p no:cacheprovider -q -rs tests/system && cd ros_ws && colcon --log-base /tmp/log test --build-base /tmp/build --install-base /tmp/install --event-handlers console_direct- && colcon --log-base /tmp/log test-result --test-result-base /tmp/build --verbose}"

locks="$(cd "$root" && git rev-parse --path-format=absolute --git-common-dir)"
got=""
command -v flock >/dev/null || got=none        # macOS has no flock: no queue there
while [ -z "$got" ]; do
    for i in $(seq "${ARM_ROS_SLOTS:-3}"); do
        exec 9>"$locks/arm-ros-slot-$i.lock"
        if flock -n 9; then got="$i"; break; fi
    done
    [ -n "$got" ] || sleep 2
done

mkdir -p "$root/ros_ws/log"
# LOCALHOST: containers share the docker bridge, without it the nodes of parallel runs discover each other
docker run --rm --memory 2g -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e PYTHONDONTWRITEBYTECODE=1 -e LIBGL_ALWAYS_SOFTWARE=1 -e ROS_LOG_DIR=/tmp/roslog \
    -v "$root":/project -w /project "$image" timeout "${ARM_ROS_TIMEOUT:-540}" bash -c '
    source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && cd ros_ws &&
    { colcon --log-base /tmp/log build --build-base /tmp/build --install-base /tmp/install > /tmp/build.log 2>&1 ||
      { cat /tmp/build.log; exit 1; }; } &&
    source /tmp/install/setup.bash && cd /project && eval "$1"' _ "$cmd"

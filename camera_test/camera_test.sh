#!/usr/bin/env bash
# What the depth camera and the vision see, on http://localhost:8081. Only the camera: no arm is connected, nothing moves.
#   camera_test/camera_test.sh                                     RealSense camera of this computer
#   camera_test/camera_test.sh low                                 smaller pictures, if the USB connection is too slow
#   camera_test/camera_test.sh --replay /data/camera/<name>.npz    a picture saved with the button on the page
# ~/arm_wipe is /data. On WSL the camera has to be attached first, in Windows as administrator: usbipd bind / attach --wsl --busid <id>,
# then here: sudo modprobe uvcvideo
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
image="${ARM_ROS_IMAGE:-ghcr.io/hobiti4/arm-ros:app}"
data="${ARM_WIPE_DIR:-$HOME/arm_wipe}"
mkdir -p "$data/log" "$data/camera"
color=1280x720x15 depth=848x480x15
[[ "${1:-}" != low ]] || { color=640x360x15 depth=640x360x15; shift; }
opts=(--rm --init --user "$(id -u):$(id -g)" -e HOME=/tmp --shm-size 512m -v "$data":/data -v "$here":/camera_test:ro -v /etc/localtime:/etc/localtime:ro
      -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e ROS_LOG_DIR=/data/log -e PYTHONDONTWRITEBYTECODE=1 -p 127.0.0.1:8081:8081)
[[ -t 0 && -t 1 ]] && opts+=(-it)
if [[ "${1:-}" != --replay ]]; then
    cameras=0
    for d in /dev/video* /dev/media*; do
        [[ -c "$d" ]] && { opts+=(--device "$d" --group-add "$(stat -c %g "$d")"); cameras=1; }
    done
    if [[ $cameras = 0 ]]; then
        echo "No camera (/dev/video*) on this computer. On WSL, in Windows as administrator: usbipd list, usbipd bind --busid <id>," \
             "usbipd attach --wsl --busid <id>; then here: sudo modprobe uvcvideo" >&2
        exit 1
    fi
    [[ ! -d /dev/bus/usb ]] || opts+=(--device /dev/bus/usb)
fi
docker image inspect "$image" > /dev/null 2>&1 || docker pull "$image"
exec docker run "${opts[@]}" "$image" bash -c '
    if [[ "${3:-}" != --replay ]]; then
        env --default-signal=INT setsid ros2 run realsense2_camera realsense2_camera_node --ros-args -r __ns:=/camera -r __node:=camera \
            -p align_depth.enable:=true -p rgb_camera.color_profile:="$1" -p depth_module.depth_profile:="$2" > /data/log/camera.log 2>&1 < /dev/null &
        trap "kill -INT -- -$! 2> /dev/null; sleep 2" EXIT
    else
        : > /data/log/camera.log
    fi
    shift 2
    python3 /camera_test/camera_test.py "$@"' camera_test "$color" "$depth" "$@"

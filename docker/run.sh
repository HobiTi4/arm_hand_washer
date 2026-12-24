#!/usr/bin/env bash
# Run the window washer from the published image, without the repository and without building anything. Linux and WSL.
#   docker/run.sh                                     simulated arm and window, RViz; the arm stays 5 cm off the glass
#   docker/run.sh scene:=board press_depth:=0.005     arguments of wipe.launch.py; docker/run.sh --show-args lists them
#   docker/run.sh python3 /app/sim/xarm7_window_head/scripts/make_scene.py /data/scene --help       any other command
# A second terminal for the operator: docker exec -it wipe bash     Stop: Ctrl-C, or docker stop wipe
#
# ~/arm_wipe is /data in the container: poc.yaml (parameters you change), log/ (logs), log/wipe_runs/ (recorded runs).
# ARM_ROS_IMAGE=ghcr.io/hobiti4/arm-ros:pr-<number>-app or :<commit>-app runs another version, ARM_WIPE_DIR uses another folder.
set -euo pipefail
image="${ARM_ROS_IMAGE:-ghcr.io/hobiti4/arm-ros:app}"
data="${ARM_WIPE_DIR:-$HOME/arm_wipe}"

mkdir -p "$data/log"
[[ -e "$data/poc.yaml" ]] || cat > "$data/poc.yaml" <<'EOF'
# The parameters you change; all others keep the values of the image. poc_defaults.yaml next to this file shows all of them
# (it is a copy, written at every start: changes there have no effect). A misspelled name is refused at the start.
/**:
  ros__parameters:
    # press_depth: -0.05
EOF

docker pull -q "$image" || echo "WARNING: cannot pull $image, using the copy on this computer if there is one" >&2
docker image inspect -f "image $image, built {{.Created}}" "$image"

# The user of this computer: the files in ~/arm_wipe stay theirs, and their X server lets RViz in
opts=(--rm --init --stop-signal SIGINT --user "$(id -u):$(id -g)" -e HOME=/tmp --shm-size 512m
      -v "$(cd "$data" && pwd)":/data -v /etc/localtime:/etc/localtime:ro
      -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e ROS_LOG_DIR=/data/log -e LIBGL_ALWAYS_SOFTWARE=1)
# `docker stop` as Ctrl-C: in a terminal ros2 launch relies on every process getting the signal itself, so docker-init sends it to
# all of them; without a terminal ros2 launch passes it on. Nodes need a few seconds to finish, Docker may kill them after 1 s
opts+=(--stop-timeout 20)
[[ -t 0 && -t 1 ]] && opts+=(-it -e TINI_KILL_PROCESS_GROUP=1)
[[ -z "${ARM_WEB_PORT:-}" ]] || opts+=(-p "127.0.0.1:$ARM_WEB_PORT:$ARM_WEB_PORT")      # arm_move/move.sh ui: for this computer only
if [[ -n "${DISPLAY:-}" ]]; then opts+=(-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix); fi

if [[ -n "${ARM_CAMERA:-}" ]]; then                                # the camera for arm_move/move.sh search
    for d in /dev/video* /dev/media*; do [[ ! -c "$d" ]] || opts+=(--device "$d" --group-add "$(stat -c %g "$d")"); done
    [[ ! -d /dev/bus/usb ]] || opts+=(--device /dev/bus/usb)
    opts+=(-p 127.0.0.1:8081:8081)
fi

if [[ $# -gt 0 && "$1" != *:=* && "$1" != -* ]]; then
    exec docker run "${opts[@]}" "$image" "$@"
fi

args=(params_file:=/data/poc.yaml)
[[ -n "${DISPLAY:-}" ]] || args+=(rviz:=false)
cameras=0
for d in /dev/video* /dev/media*; do            # the driver of the RealSense camera reads it through these
    [[ -c "$d" ]] && { opts+=(--device "$d" --group-add "$(stat -c %g "$d")"); cameras=1; }
done
[[ -d /dev/bus/usb ]] && opts+=(--device /dev/bus/usb)
if [[ " $* " == *" arm:=real "* ]]; then
    echo "THE REAL ARM: a person stands at the emergency stop, the workspace is free." >&2
    opts+=(--network host)
    if [[ " $* " == *" window:=camera "* && $cameras = 0 ]]; then
        echo "No camera (/dev/video*) on this computer. On WSL, in Windows as administrator: usbipd list, usbipd bind --busid <id>," \
             "usbipd attach --wsl --busid <id>. Without a camera: window:=manual" >&2
        exit 1
    fi
fi

exec docker run --name wipe "${opts[@]}" "$image" bash -c '
    cp /app/ros_ws/install/window_washer/share/window_washer/config/poc.yaml /data/poc_defaults.yaml
    exec ros2 launch window_washer wipe.launch.py "$@"' wipe "${args[@]}" "$@"

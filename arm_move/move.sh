#!/usr/bin/env bash
# Move the arm by typed commands, see README.md in this folder. Needs only Docker and this repository.
#   arm_move/move.sh                      simulated arm, moves nothing real
#   arm_move/move.sh tool:=gripper        the same with the gripper; arm.launch.py lists the arguments
#   arm_move/move.sh search tool:=gripper with the camera: `calib` and `search`, see arm_search.py; pictures on http://localhost:8081
#   arm_move/move.sh ui tool:=gripper     buttons on http://localhost:8080 instead of typed commands
# ~/arm_wipe is /data in the container: arm_poses.yaml (saved poses), your files for `play` (air_wipe.txt: two wiping lanes in the
# air), log/arm_launch.log, log/bags/<time>: a rosbag of every run with the joints, the trajectories and the messages.
set -euo pipefail
if [[ "${1:-}" != --in-container ]]; then
    set -- "${@//[^[:ascii:]]/}"                              # a Cyrillic letter typed by accident at the end of a pasted command
    echo "arguments: $*"
    here="$(cd "$(dirname "$0")" && pwd)"
    data="${ARM_WIPE_DIR:-$HOME/arm_wipe}"
    mkdir -p "$data/arm_move"
    cp "$here"/{arm_move.py,arm_guard.py,link_points.npz,arm_ui.py,ui.html,arm.launch.py,move.sh} "$data/arm_move/"
    cp "$here/air_wipe.txt" "$data/"
    if [[ "${1:-}" == search ]]; then
        cp "$here"/arm_search.py "$here"/../camera_test/{camera_test.py,hand_eye.py,page.html,board.html,charuco.png} "$data/arm_move/"
        export ARM_CAMERA=1
        if [[ " $* " == *" arm:=real "* ]] && ! compgen -G "/dev/video*" > /dev/null; then
            echo "No camera (/dev/video*). In Windows: usbipd attach --wsl --busid <id>, then here: sudo modprobe uvcvideo" >&2
            exit 1
        fi
    fi
    [[ " $* " != *" arm:=real "* ]] || echo "THE REAL ARM: a person stands at the emergency stop, nobody is within its reach." >&2
    [[ "${1:-}" != ui ]] || export ARM_WEB_PORT=8080           # run.sh opens it for this computer only
    exec "$here/../docker/run.sh" bash /data/arm_move/move.sh --in-container "$@"
fi
shift
program=arm_move.py
[[ "${1:-}" != ui ]] || { program=arm_ui.py; shift; }
[[ "${1:-}" != search ]] || { program=arm_search.py; shift; }
log=/data/log/arm_launch.log
rm -f /data/log/arm_setup.yaml                                # of the run before: the others wait for the new one
: > "$log"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1                # small matrices: more threads only disturb the others
eyes=() eye_cores=() arm_cores=()
if [[ $program == arm_search.py && $(nproc) -ge 8 ]]; then     # the arm must not wait for the pictures
    eye_cores=(taskset -c 0-3) arm_cores=(taskset -c "4-$(($(nproc) - 1))")
fi
# --default-signal: a script starts background programs with Ctrl-C ignored, and `finish` ends them with it. In its own session: Ctrl-C must reach only arm_move.py, which stops the arm; the arm's driver has to live on
env --default-signal=INT setsid "${arm_cores[@]}" ros2 launch /data/arm_move/arm.launch.py "$@" > "$log" 2>&1 < /dev/null &
launch=$!
bag="/data/log/bags/$(date +%F_%H-%M-%S)"
mkdir -p /data/log/bags
env --default-signal=INT setsid ros2 bag record -o "$bag" --topics /joint_states /xarm/joint_states /xarm/robot_states /xarm7_traj_controller/controller_state \
    /arm_move/guard /wipe/stop /rosout /tf /tf_static /robot_description > /data/log/bag.log 2>&1 < /dev/null &
bagger=$!
env --default-signal=INT setsid "${arm_cores[@]}" python3 /data/arm_move/arm_guard.py > /data/log/guard.log 2>&1 < /dev/null &
guard=$!
if [[ $program == arm_search.py ]]; then
    if [[ " $* " == *" arm:=real "* ]]; then
        env --default-signal=INT setsid "${eye_cores[@]}" ros2 run realsense2_camera realsense2_camera_node --ros-args -r __ns:=/camera -r __node:=camera \
            -p align_depth.enable:=true -p rgb_camera.color_profile:=1280x720x15 -p depth_module.depth_profile:=848x480x15 > /data/log/camera.log 2>&1 < /dev/null &
    else
        env --default-signal=INT setsid "${eye_cores[@]}" ros2 run window_washer sim_camera --ros-args $([[ ! -e /data/sim_scene.xml ]] || echo "-p scene_xml:=/data/sim_scene.xml") > /data/log/camera.log 2>&1 < /dev/null &
    fi
    eyes+=($!)
    env --default-signal=INT setsid "${eye_cores[@]}" python3 /data/arm_move/camera_test.py > /data/log/camera_page.log 2>&1 < /dev/null &
    eyes+=($!)
fi
finish() {
    for group in "${eyes[@]}" "$guard" "$bagger" "$launch"; do                       # the bag first, so that it is complete
        kill -INT -- "-$group" 2> /dev/null || true
        for _ in $(seq 50); do kill -0 "$group" 2> /dev/null || break; sleep 0.2; done
        kill -KILL -- "-$group" 2> /dev/null || true
    done
    echo "recorded: ~/arm_wipe${bag#/data}"
}
trap finish EXIT
"${arm_cores[@]}" python3 "/data/arm_move/$program" || { echo "--- end of $log (~/arm_wipe/log):"; tail -n 15 "$log"; exit 1; }

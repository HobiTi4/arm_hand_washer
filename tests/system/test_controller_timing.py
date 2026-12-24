"""The arm must not jump along its trajectory when time misbehaves: the real joint_trajectory_controller on fake hardware.

- The wall clock is stepped (WSL does that every 30 s, by -0.5 and +3.2 s). The controller goes by the steady clock. It did
  not before joint_trajectory_controller 4.17 and controller_manager 4.28, and the apt versions in the image are not pinned.
- The controller's process freezes: the tolerances of stall_guard have to stop the arm, in the middle and over the end.
"""
import os
from pathlib import Path
import signal
import struct
import subprocess
import time

import numpy as np
import pytest
import yaml
from helpers import start, stop
from window_washer.contact_force import JOINTS
from window_washer.stall_guard import goal_tolerances
from window_washer.topics import JOINT_STATES_TOPIC, TRAJECTORY_ACTION

POC = Path(__file__).parents[2] / "ros_ws/src/window_washer/config/poc.yaml"
SPEED = 0.05                                    # [rad/s] of joint 7
STEPS = {2.0: 3.2, 4.0: 2.7, 6.0: -3.0}         # time in the motion [s]: wall clock ahead of the true one by [s]
STALL = 2.0                                     # [s]


@pytest.fixture
def arm(ros, out_dir, tmp_path):
    """Fake hardware whose processes see a shifted wall clock. Yields the launch process and the function that sets the shift [s]."""
    library, shift = tmp_path / "clock_shift.so", tmp_path / "shift"
    subprocess.run(["gcc", "-shared", "-fPIC", "-o", library, Path(__file__).with_name("clock_shift.c"), "-ldl"], check=True)
    shift.write_bytes(struct.pack("d", 0.0))

    def set_shift(seconds):
        with open(shift, "r+b") as f:           # in place: the processes have mapped this file
            f.write(struct.pack("d", seconds))

    # no shared memory between these processes and the test: they are frozen, and their clock differs, while they hold its locks
    env = {**os.environ, "LD_PRELOAD": str(library), "CLOCK_SHIFT_FILE": str(shift), "FASTDDS_BUILTIN_TRANSPORTS": "UDPv4"}
    with open(out_dir / "controller_timing.log", "w") as log:
        proc = start(["ros2", "launch", "window_washer_description", "fake_moveit.launch.py", "show_rviz:=false"], stdout=log,
                     stderr=subprocess.STDOUT, env=env)
        try:
            yield proc, set_shift
        finally:
            stop(proc)


@pytest.mark.timing
def test_no_jump_along_the_trajectory(ros, arm):
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from control_msgs.msg import JointTrajectoryControllerState
    from rclpy.action import ActionClient
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectoryPoint

    Result = FollowJointTrajectory.Result
    launch, set_shift = arm
    max_lag = yaml.safe_load(POC.read_text())["/**"]["ros__parameters"]["max_lag"]
    node, track = ros.create_node("controller_timing_test"), []    # (steady time, shift the arm's processes see, joint 7)

    def on_joints(msg):
        if set(JOINTS) <= set(msg.name):
            stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            track.append((time.monotonic(), stamp - time.time(), msg.position[msg.name.index(JOINTS[6])]))

    node.create_subscription(JointState, JOINT_STATES_TOPIC, on_joints, 100)
    client = ActionClient(node, FollowJointTrajectory, TRAJECTORY_ACTION)
    active = []             # the controller sends its state only when it is active; a goal it gets while it is starting is lost
    node.create_subscription(JointTrajectoryControllerState, TRAJECTORY_ACTION.rsplit("/", 1)[0] + "/controller_state", active.append, 1)

    def turn(seconds, events, guarded=False):
        """Turns joint 7 at SPEED for `seconds`; events: time in the motion -> function. Returns (error code of the result,
        duration, and the rows of `track`)."""
        q0 = track[-1][2]
        path = np.zeros((2, 7))
        path[:, 6] = q0, q0 + SPEED * seconds
        goal = FollowJointTrajectory.Goal(**(goal_tolerances(np.array([0, seconds]), path, max_lag) if guarded else {}))
        goal.trajectory.joint_names = JOINTS
        goal.trajectory.points = [JointTrajectoryPoint(positions=path[1].tolist(), time_from_start=Duration(sec=seconds))]
        sent = client.send_goal_async(goal)
        ros.spin_until_future_complete(node, sent, timeout_sec=5.0)
        assert sent.result().accepted
        result, t0, events = sent.result().get_result_async(), time.monotonic(), dict(events)
        while not result.done() and time.monotonic() - t0 < seconds + 10:
            if events and time.monotonic() - t0 > min(events):
                events.pop(min(events))()
            ros.spin_once(node, timeout_sec=0.02)
        took = time.monotonic() - t0
        assert result.done() and not events, f"result {result.result()} after {took:.2f} s"
        while time.monotonic() - t0 < took + 0.5:           # the result may come before the joint states of the last jump
            ros.spin_once(node, timeout_sec=0.02)
        return result.result().result.error_code, took, np.array([row for row in track if row[0] >= t0]).T

    def freeze():
        pid = int(subprocess.check_output(["pgrep", "-g", str(launch.pid), "-f", "lib/controller_manager/ros2_control_node"]))
        os.kill(pid, signal.SIGSTOP)
        time.sleep(STALL)
        os.kill(pid, signal.SIGCONT)

    try:
        end = time.monotonic() + 60.0
        while not (track and active and client.server_is_ready()):
            assert time.monotonic() < end, "fake hardware did not start"
            ros.spin_once(node, timeout_sec=0.1)

        code, took, (t, seen, q) = turn(10, {at: lambda s=s: set_shift(s) for at, s in STEPS.items()})
        assert seen.max() > 3.0 and seen.min() < -2.8, "the arm's processes did not see the steps: this shows nothing"
        ahead = (q - q[0]) / SPEED - (t - t[0])             # a message that comes late only makes this smaller
        print(f"wall clock {seen.min():+.2f}..{seen.max():+.2f} s: {took:.2f} s for 10 s, at most {ahead.max():.3f} s ahead")
        assert code == Result.SUCCESSFUL and ahead.max() < 0.3 and 9.7 < took < 12.0

        code, took, _ = turn(3, {}, guarded=True)
        assert code == Result.SUCCESSFUL, "the tolerances are too tight for an undisturbed motion"

        for name, seconds, at, error in (("middle", 6, 1.0, Result.PATH_TOLERANCE_VIOLATED), ("end", 3, 1.3, Result.GOAL_TOLERANCE_VIOLATED)):
            for guarded in (False, True):
                code, took, (_, _, q) = turn(seconds, {at: freeze}, guarded)
                jump = np.abs(np.diff(q)).max()
                print(f"frozen for {STALL} s over the {name}, guarded {guarded}: jump of {jump:.4f} rad, error code {code} after {took:.2f} s")
                if guarded:
                    assert code == error and jump < 0.02
                else:                                       # otherwise the controller helps itself and stall_guard is not needed
                    assert code == Result.SUCCESSFUL and jump > 0.06
    finally:
        node.destroy_node()

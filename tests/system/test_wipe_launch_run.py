"""wipe.launch.py with real processes on simulated arms: everything comes up with the values of the command line, every way to
stop it stops the arm, a frozen computer does not make the arm jump, and a second run next to the first is refused. What it
would start for the real arm is checked in ros_ws/src/window_washer/test/test_wipe_launch.py, without starting it."""
import os
import pty
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import simlib
import yaml
from helpers import start, stop
from window_washer.contact_force import JOINTS
from window_washer.topics import JOINT_STATES_TOPIC, STOP_TOPIC, TRAJECTORY_ACTION

POC = simlib.CONFIG.parents[1] / "window_washer" / "config" / "poc.yaml"
HOME_Q = np.array(yaml.safe_load(POC.read_text())["/**"]["ros__parameters"]["home_q"])


def pids(executable):
    """Processes that `ros2 launch` started from <package>/<executable>."""
    out = subprocess.run(["pgrep", "-f", f"lib/{executable}"], capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


def has(executable):
    """Is the PR with this node merged?"""
    from ament_index_python.packages import get_package_prefix
    return (Path(get_package_prefix("window_washer")) / "lib" / "window_washer" / executable).exists()


class Run:
    """A running wipe.launch.py and a node that watches the arm and can move it."""

    def __init__(self, ros, log, arm, terminal=False):
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient
        from sensor_msgs.msg import JointState

        self.ros, self.log, self.arm = ros, Path(log), arm
        self.node, self.track = ros.create_node("wipe_launch_test"), []         # track: (steady time, joint angles)
        self.node.create_subscription(JointState, JOINT_STATES_TOPIC, self.on_joints, 50)
        self.client = ActionClient(self.node, FollowJointTrajectory, TRAJECTORY_ACTION)
        with open(self.log, "w") as out:
            self.launch = start(["ros2", "launch", "window_washer", "wipe.launch.py", f"arm:={arm}", "rviz:=false", "press_depth:=-0.03"],
                                stdin=pty.openpty()[1] if terminal else subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)

    def on_joints(self, msg):
        if set(JOINTS) <= set(msg.name):
            self.track.append((time.monotonic(), np.array([msg.position[msg.name.index(j)] for j in JOINTS])))

    def wait(self, done, timeout, what):
        end = time.monotonic() + timeout
        while not done():
            assert time.monotonic() < end, what
            assert self.launch.poll() is None, "the launch ended by itself"
            self.ros.spin_once(self.node, timeout_sec=0.02)

    def wait_ready(self):
        self.wait(lambda: self.track and np.abs(self.track[-1][1] - HOME_Q).max() < 0.01, 90, "the arm did not come to home_q")
        self.wait(lambda: self.client.server_is_ready() and "waiting for a run" in self.log.read_text(), 60, "not all nodes came up")
        if has("safety_monitor"):
            self.wait(lambda: self.node.count_publishers(STOP_TOPIC), 60, "no safety_monitor")

    def turn(self):
        """Turns joint 7 slowly, by 1 rad in 10 s, and returns when it moves -> future of the result."""
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        goal.trajectory.points = [JointTrajectoryPoint(positions=(self.track[-1][1] + np.eye(7)[6]).tolist(), time_from_start=Duration(sec=10))]
        q0, sent = self.track[-1][1][6], self.client.send_goal_async(goal)
        self.wait(sent.done, 10, "no answer to the goal")
        assert sent.result().accepted
        self.wait(lambda: self.track[-1][1][6] - q0 > 0.1, 15, "the arm does not move")
        return sent.result().get_result_async()

    def ends_after(self, action):
        """Calls action() while the arm moves; everything must end within 15 s. Returns the seconds to the last motion."""
        t0 = time.monotonic()
        action()
        while self.launch.poll() is None and time.monotonic() - t0 < 15:
            self.ros.spin_once(self.node, timeout_sec=0.02)
        assert self.launch.poll() is not None, "the launch goes on"
        assert not pids("window_washer/"), "processes are left"
        assert "escalating to 'SIGKILL'" not in "\n".join(li for li in self.log.read_text().splitlines() if "move_group" not in li)
        t, q7 = np.array([s for s, _ in self.track]), np.array([q[6] for _, q in self.track])
        last = t[1:][np.abs(np.diff(q7)) > 1e-5][-1] - t0
        print(f"{self.arm}: last motion {last:.2f} s later, all ended after {time.monotonic() - t0:.1f} s")
        return last

    def close(self):
        self.node.destroy_node()
        stop(self.launch)


@pytest.fixture
def run(ros, out_dir, request):
    """run(arm, ...) -> Run that is ready"""
    runs = []

    def begin(arm, **kwargs):
        runs.append(Run(ros, out_dir / f"{request.node.name}.log", arm, **kwargs))
        runs[-1].wait_ready()
        return runs[-1]
    yield begin
    for r in runs:
        r.close()


@pytest.mark.parametrize("arm", ["mujoco", "fake"])
def test_without_a_watcher_nothing_goes_on(run, arm):
    from rcl_interfaces.srv import GetParameters
    r = run(arm)
    client = r.node.create_client(GetParameters, "/run_recorder/get_parameters")         # it stores all parameters of a run
    r.wait(client.service_is_ready, 20, "no run_recorder")
    answer = client.call_async(GetParameters.Request(names=["press_depth", "max_contact_force"]))
    r.wait(answer.done, 10, "no parameters from run_recorder")
    assert [v.double_value for v in answer.result().values] == [-0.03, 35.0]

    r.turn()
    (watcher,) = pids("window_washer/safety_monitor" if has("safety_monitor") else "window_washer/contact_monitor")
    assert r.ends_after(lambda: os.kill(watcher, signal.SIGKILL)) < 1.0


@pytest.mark.parametrize("terminal", [True, False])
def test_docker_stop_stops_the_arm(run, terminal):
    """docker/run.sh: with a terminal docker-init sends SIGINT to all processes (as Ctrl-C does), without one to ros2 launch only."""
    r = run("fake", terminal=terminal)
    r.turn()
    assert r.ends_after(lambda: (os.killpg if terminal else os.kill)(r.launch.pid, signal.SIGINT)) < 0.5


def test_a_frozen_computer_and_a_second_run(run):
    """On fake hardware, which has the controller of the real arm."""
    from control_msgs.action import FollowJointTrajectory
    r = run("fake")
    r.wait(lambda: "constraints.joint7.trajectory successful" in r.log.read_text(), 60, "path error not limited")
    result = r.turn()
    (controller,) = pids("controller_manager/ros2_control_node")
    os.kill(controller, signal.SIGSTOP)
    time.sleep(1.0)
    before = r.track[-1][1][6]
    os.kill(controller, signal.SIGCONT)
    r.wait(result.done, 5, "the controller goes on after a freeze")
    assert result.result().result.error_code == FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED
    assert r.track[-1][1][6] - before < 0.03, "the arm jumped"

    # somebody starts a simulation in the operator's second terminal: its go_home would move the arm of the first run
    q = r.track[-1][1]
    second = subprocess.run(["ros2", "launch", "window_washer", "wipe.launch.py", "arm:=fake", "rviz:=false"], capture_output=True, text=True,
                            timeout=60)
    assert second.returncode != 0
    assert "an arm is already running here" in second.stdout + second.stderr
    r.wait(lambda: r.track[-1][0] > time.monotonic() - 0.1, 5, "no joint states")
    assert np.abs(r.track[-1][1] - q).max() < 1e-3, "the second run moved the arm of the first one"

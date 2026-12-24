"""wipe.launch.py with real processes on simulated arms: everything comes up with the values of the command line, a frozen
computer does not make the arm jump, and nothing goes on without safety_monitor. What it would start for the real arm is
checked in ros_ws/src/window_washer/test/test_wipe_launch.py, without starting it."""
import os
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


def pids(executable):
    """Processes that `ros2 launch` started from <package>/<executable>."""
    out = subprocess.run(["pgrep", "-f", f"lib/{executable}"], capture_output=True, text=True).stdout
    return [int(p) for p in out.split()]


@pytest.mark.parametrize("arm", ["mujoco", "fake"])
def test_a_run_comes_up_and_ends_when_safety_monitor_dies(ros, out_dir, arm):
    from ament_index_python.packages import get_package_prefix
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from rcl_interfaces.srv import GetParameters
    from rclpy.action import ActionClient
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectoryPoint
    from window_washer.window_msg import WINDOW_TOPIC

    here = Path(get_package_prefix("window_washer")) / "lib" / "window_washer"
    if not all((here / name).exists() for name in ("safety_monitor", "run_recorder")):
        pytest.skip("safety_monitor or run_recorder is not merged yet")
    home = np.array(yaml.safe_load(POC.read_text())["/**"]["ros__parameters"]["home_q"])
    node, track = ros.create_node("wipe_launch_test"), []

    def on_joints(msg):
        if set(JOINTS) <= set(msg.name):
            track.append((time.monotonic(), np.array([msg.position[msg.name.index(j)] for j in JOINTS])))

    def wait(done, timeout, what):
        end = time.monotonic() + timeout
        while not done():
            assert time.monotonic() < end, what
            assert launch.poll() is None, "the launch ended by itself"
            ros.spin_once(node, timeout_sec=0.02)

    def turn():
        """Turns joint 7 slowly, by 1 rad in 10 s, and returns when it moves -> future of the result."""
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        goal.trajectory.points = [JointTrajectoryPoint(positions=(track[-1][1] + np.eye(7)[6]).tolist(), time_from_start=Duration(sec=10))]
        q0, sent = track[-1][1][6], client.send_goal_async(goal)
        wait(sent.done, 10, "no answer to the goal")
        assert sent.result().accepted
        wait(lambda: track[-1][1][6] - q0 > 0.1, 15, "the arm does not move")
        return sent.result().get_result_async()

    node.create_subscription(JointState, JOINT_STATES_TOPIC, on_joints, 50)
    client = ActionClient(node, FollowJointTrajectory, TRAJECTORY_ACTION)
    parameters = node.create_client(GetParameters, "/run_recorder/get_parameters")         # it stores all parameters of a run
    log = open(out_dir / f"wipe_launch_{arm}.log", "w")
    launch = start(["ros2", "launch", "window_washer", "wipe.launch.py", f"arm:={arm}", "rviz:=false", "press_depth:=-0.03"],
                   stdout=log, stderr=subprocess.STDOUT)
    try:
        wait(lambda: track and np.abs(track[-1][1] - home).max() < 0.01, 90, "the arm did not come to home_q")
        wait(lambda: node.count_publishers(STOP_TOPIC) >= 1 and node.count_publishers(WINDOW_TOPIC) == 1
             and client.server_is_ready() and parameters.service_is_ready(), 60, "not all nodes came up")
        answer = parameters.call_async(GetParameters.Request(names=["press_depth", "max_contact_force"]))
        wait(answer.done, 10, "no parameters from run_recorder")
        assert [v.double_value for v in answer.result().values] == [-0.03, 35.0]

        if arm == "fake":                                       # the controller of the real arm, too
            wait(lambda: "constraints.joint7.trajectory successful" in Path(log.name).read_text(), 60, "path error not limited")
            result = turn()
            (controller,) = pids("controller_manager/ros2_control_node")
            os.kill(controller, signal.SIGSTOP)
            time.sleep(1.0)
            before = track[-1][1][6]
            os.kill(controller, signal.SIGCONT)
            wait(result.done, 5, "the controller goes on after a freeze")
            assert result.result().result.error_code == FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED
            assert track[-1][1][6] - before < 0.03, "the arm jumped"

        turn()
        (monitor,) = pids("window_washer/safety_monitor")
        killed = time.monotonic()
        os.kill(monitor, signal.SIGKILL)
        while launch.poll() is None and time.monotonic() - killed < 30:
            ros.spin_once(node, timeout_sec=0.02)
        ended = time.monotonic() - killed
        assert launch.poll() is not None, "the launch goes on without safety_monitor"
        t, q = np.array([s for s, _ in track]), np.array([x for _, x in track])
        moving = t[1:][np.abs(np.diff(q[:, 6])) > 1e-5]
        print(f"{arm}: last motion {moving[-1] - killed:.2f} s after the kill, launch ended after {ended:.1f} s")
        assert moving[-1] - killed < 1.0 and t[-1] - killed < 5.0
        assert not pids("window_washer/"), "processes are left"
    finally:
        node.destroy_node()
        stop(launch)
        log.close()

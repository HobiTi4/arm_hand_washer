"""run_recorder node: a run published on the ROS topics ends up on disk, also if the recorder is stopped or killed."""
import os
import signal
import subprocess
import time

import numpy as np
import pytest
import simlib
from helpers import start, stop
from window_washer.contact_force import JOINTS
from window_washer.run_log import load_run
from window_washer.topics import FORCE_TRUE_TOPIC, JOINT_STATES_TOPIC, STATE_TOPIC, STOP_TOPIC
from window_washer.window import Window

POC = simlib.SIM.parents[1] / "ros_ws" / "src" / "window_washer" / "config" / "poc.yaml"


class Robot:
    """Publishes what the arm, the monitor and the scenario publish during a run."""

    def __init__(self, ros):
        from geometry_msgs.msg import WrenchStamped
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64, String
        from window_washer.contact_monitor import WRENCH_TOPIC
        from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg
        self.JointState, self.WrenchStamped, self.Float64, self.String = JointState, WrenchStamped, Float64, String
        self.node = ros.create_node("run_recorder_test")
        pub = self.node.create_publisher
        self.joints, self.wrench = pub(JointState, JOINT_STATES_TOPIC, 10), pub(WrenchStamped, WRENCH_TOPIC, 10)
        self.true, self.stop = pub(Float64, FORCE_TRUE_TOPIC, 10), pub(String, STOP_TOPIC, 10)
        self.state = pub(String, STATE_TOPIC, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.window = pub(to_msg(Window.from_yaml(simlib.WINDOW_SIM)).__class__, WINDOW_TOPIC, WINDOW_QOS)
        self.window.publish(to_msg(Window.from_yaml(simlib.WINDOW_SIM)))

    def wait_for_recorder(self, timeout=20.0):
        t0 = time.monotonic()
        while self.joints.get_subscription_count() == 0 or self.state.get_subscription_count() == 0:
            assert time.monotonic() < t0 + timeout, "the recorder does not listen"
            time.sleep(0.05)
        time.sleep(0.5)

    def move(self, n, force=True):
        """n joint states at 100 Hz, joint1 counts them; with or without force data."""
        for i in range(n):
            js = self.JointState(name=JOINTS[::-1], position=(simlib.WORK_Q + [0.001 * i, 0, 0, 0, 0, 0, 0])[::-1].tolist(),
                                 velocity=[0.0] * 7, effort=np.arange(7.0)[::-1].tolist())
            js.header.stamp = self.node.get_clock().now().to_msg()
            if force:
                w = self.WrenchStamped()
                w.wrench.force.z = 17.0
                self.wrench.publish(w)
                self.true.publish(self.Float64(data=18.0))
            self.joints.publish(js)
            time.sleep(0.01)


@pytest.fixture
def robot(ros):
    r = Robot(ros)
    yield r
    r.node.destroy_node()


@pytest.fixture
def recorder(tmp_path):
    proc = start(["ros2", "run", "window_washer", "run_recorder", "--ros-args", "--params-file", str(POC), "-p", f"runs_dir:={tmp_path}"],
                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    yield proc
    stop(proc)
    print(proc.stdout.read())


def wait_for(condition, timeout=10.0):
    t0 = time.monotonic()
    while not condition():
        assert time.monotonic() < t0 + timeout, "timeout"
        time.sleep(0.05)


def test_a_run_from_the_first_to_the_last_state(robot, recorder, tmp_path):
    say = lambda text: robot.state.publish(robot.String(data=text))
    say("waiting: start service")
    robot.wait_for_recorder()
    robot.move(20)
    assert not list(tmp_path.iterdir())                        # nothing is recorded before the run
    say("wiping: lane 1")
    time.sleep(0.2)
    robot.move(100)
    robot.move(50, force=False)
    robot.stop.publish(robot.String(data="force 40 N"))
    say("stopped: force 40 N")
    robot.move(20, force=False)
    wait_for(lambda: list(tmp_path.glob("*/run.npz")))
    say("wiping: lane 1")                                      # a second run gets its own folder
    wait_for(lambda: len(list(tmp_path.iterdir())) == 2)

    info, x = load_run(sorted(tmp_path.iterdir())[0], simlib.TOOL_XML)
    assert info["result"] == "stopped" and info["reasons"] == ["force 40 N"]
    assert [e[1] for e in info["events"]] == ["wiping: lane 1", "stop: force 40 N", "stopped: force 40 N"]
    assert info["press_depth"] == -0.05 and info["parameters"]["wipe_speed"] == 0.05
    assert info["window"]["position"] == pytest.approx([0.75, 0, 0.45])
    n = len(x["t"])
    assert 160 <= n <= 170 and x["t"][0] == 0 and np.all(np.diff(x["t"]) > 0) and 1.5 < x["t"][-1] < 5
    assert np.allclose(x["tau"], np.arange(7.0)) and np.allclose(x["q"][:, 1:], simlib.WORK_Q[1:])      # joint order
    assert np.allclose(x["force_true"][5:95], 18.0) and np.allclose(x["force_est"][5:95], 17.0)
    assert np.isnan(x["force_true"][-20:]).all() and np.isnan(x["force_est"][-20:]).all()       # old values are not kept


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGKILL])
def test_ctrl_c_and_kill_keep_the_data(robot, recorder, tmp_path, sig):
    robot.state.publish(robot.String(data="wiping: lane 1"))
    robot.wait_for_recorder()
    robot.move(100)
    time.sleep(0.2)
    os.killpg(recorder.pid, sig)
    recorder.wait(timeout=20)
    (folder,) = tmp_path.iterdir()
    assert (folder / "run.npz").exists() == (sig == signal.SIGINT)
    info, x = load_run(folder, simlib.TOOL_XML)
    assert info["result"] == "interrupted" and len(x["t"]) >= 95
    assert np.isfinite(x["tcp_pos"]).all()

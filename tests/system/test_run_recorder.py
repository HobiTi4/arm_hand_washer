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
from window_washer.run_log import format_plan, load_run
from window_washer.topics import (FORCE_TRUE_TOPIC, JOINT_STATES_TOPIC, LANE, STATE_TOPIC, STOP_TOPIC, STOPPED,
                                  WAIT_CONFIRM, WRENCH_TOPIC, format_state)
from window_washer.window import Window

POC = simlib.SIM.parents[1] / "ros_ws" / "src" / "window_washer" / "config" / "poc.yaml"


class Robot:
    """Publishes what the arm, the monitor and the scenario publish during a run."""

    def __init__(self, ros):
        from geometry_msgs.msg import WrenchStamped
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64, String
        from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg
        self.JointState, self.WrenchStamped, self.Float64, self.String = JointState, WrenchStamped, Float64, String
        self.node = ros.create_node("run_recorder_test")
        pub = self.node.create_publisher
        self.joints, self.wrench = pub(JointState, JOINT_STATES_TOPIC, 10), pub(WrenchStamped, WRENCH_TOPIC, 10)
        self.true, self.stop = pub(Float64, FORCE_TRUE_TOPIC, 10), pub(String, STOP_TOPIC, 10)
        self.state = pub(String, STATE_TOPIC, WINDOW_QOS)
        window = to_msg(Window.from_yaml(simlib.WINDOW_SIM))
        self.window = pub(type(window), WINDOW_TOPIC, WINDOW_QOS)
        self.window.publish(window)

    def say(self, state, detail=""):
        self.state.publish(self.String(data=format_state(state, detail)))
        time.sleep(0.2)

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
                w = self.WrenchStamped(header=js.header)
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


@pytest.mark.timing
def test_a_run_from_the_search_to_the_stop(robot, recorder, tmp_path):
    robot.say("IDLE")
    robot.wait_for_recorder()
    robot.move(20)
    assert not list(tmp_path.iterdir())                        # nothing is recorded before the run
    robot.say("SEARCHING")
    robot.move(30)
    robot.say("PLANNING")
    robot.say(WAIT_CONFIRM, format_plan(0.005, 0.9, ["lane 1: bottom out of reach"]))
    robot.move(20)                                             # the arm should stand still now: the record shows if not
    robot.say("TRANSFER")
    robot.move(20)
    robot.say(LANE, 0)
    robot.move(50)
    robot.move(50, force=False)
    for _ in range(3):                                         # a stop is repeated until the state is STOPPED
        robot.stop.publish(robot.String(data="force 40 N"))
    robot.say(STOPPED, "force 40 N")
    robot.move(20, force=False)
    wait_for(lambda: list(tmp_path.glob("*/run.npz")))

    info, x = load_run(next(tmp_path.iterdir()), simlib.TOOL_XML)
    assert info["result"] == STOPPED and info["reasons"] == ["force 40 N"]
    assert info["plan"] == dict(press_depth=0.005, coverage=0.9, notes="lane 1: bottom out of reach")
    t_event = {text.split(":")[0]: t for t, text in info["events"]}
    assert [text for _, text in info["events"]] == [
        "SEARCHING", "PLANNING", "WAIT_CONFIRM: press_depth=0.0050 coverage=0.900 notes=lane 1: bottom out of reach",
        "TRANSFER", "LANE: 0", "/wipe/stop: force 40 N", "STOPPED: force 40 N"]
    assert info["parameters"]["wipe_speed"] == 0.04 and info["window"]["position"] == pytest.approx([0.75, 0, 0.45])
    t, lane, n = x["t"], x["lane"], len(x["t"])
    assert 185 <= n <= 190 and 0 <= t[0] < 0.5 and np.all(np.diff(t) > 0)
    assert np.sum((t > t_event["WAIT_CONFIRM"]) & (t < t_event["TRANSFER"])) == pytest.approx(20, abs=2)
    assert np.sum(lane == 0) == pytest.approx(100, abs=3) and set(lane) == {-1, 0}
    assert np.all(lane[(t > t_event["LANE"]) & (t < t_event["STOPPED"])] == 0) and np.all(lane[-15:] == -1)
    assert np.allclose(x["tau"], np.arange(7.0)) and np.allclose(x["q"][:, 1:], simlib.WORK_Q[1:])      # joint order
    i = np.flatnonzero(lane == 0)[5:45]                        # not the first ones: before them there was no force for 0.2 s
    assert np.allclose(x["force_true"][i], 18.0) and np.allclose(x["force_est"][i], 17.0)
    assert np.isnan(x["force_true"][-20:]).all() and np.isnan(x["force_est"][-20:]).all()       # old values are not kept


def test_a_stop_right_after_done_is_the_result(robot, recorder, tmp_path):
    robot.say("TRANSFER")
    robot.wait_for_recorder()
    robot.say("DONE")
    robot.say(STOPPED, "force 40 N")
    robot.say("IDLE")
    wait_for(lambda: list(tmp_path.glob("*/run.npz")))
    info, _ = load_run(next(tmp_path.iterdir()), simlib.TOOL_XML)
    assert info["result"] == STOPPED and info["reasons"] == ["force 40 N"]
    assert [text for _, text in info["events"]] == ["TRANSFER", "DONE", "STOPPED: force 40 N", "IDLE"]
    robot.say("TRANSFER")                                      # the next run gets its own folder
    wait_for(lambda: len(list(tmp_path.iterdir())) == 2)


def test_a_folder_that_cannot_be_written_fails_before_the_run(ros):
    out = subprocess.run(["ros2", "run", "window_washer", "run_recorder", "--ros-args", "-p", "runs_dir:=/proc/nope"],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode != 0 and "/proc/nope" in out.stderr


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGKILL])
def test_ctrl_c_and_kill_keep_the_data(robot, recorder, tmp_path, sig):
    robot.say(LANE, 1)                                         # the recorder starts in the middle of a run
    robot.wait_for_recorder()
    robot.move(100)
    time.sleep(0.2)
    os.killpg(recorder.pid, sig)
    recorder.wait(timeout=20)
    (folder,) = tmp_path.iterdir()
    assert (folder / "run.npz").exists() == (sig == signal.SIGINT)
    info, x = load_run(folder, simlib.TOOL_XML)
    assert info["result"] == "INTERRUPTED" and len(x["t"]) >= 95
    assert np.isfinite(x["tcp_pos"]).all() and np.all(x["lane"] == 1)

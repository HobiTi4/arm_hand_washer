"""The wiping scenario with everything around it, driven as the operator does it: start, stop and reset, and the states it publishes."""
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml
from helpers import start, stop
from window_washer.contact_force import JOINTS
from window_washer.topics import (JOINT_STATES_TOPIC, RESET_SERVICE, START_SERVICE, STATE_TOPIC, STOP_TOPIC, STOPPED,
                                  TRAJECTORY_ACTION, parse_state)

POC = Path(__file__).resolve().parents[2] / "ros_ws" / "src" / "window_washer" / "config" / "poc.yaml"
HOME = yaml.safe_load(POC.read_text())["/**"]["ros__parameters"]["home_q"]
# the real entry point; transfers at the full joint speed, the limits of the TCP stay as they are given
FAST = "import window_washer.executor as e; e.JOINT_SPEED_SCALE = 0.4; from window_washer.wipe_scenario import main; main()"


def node_command(name, **parameters):
    """`ros2 run` of one of our nodes with config/poc.yaml and the given parameters above it."""
    return ["ros2", "run", "window_washer", name, *ros_args(**parameters)]


def ros_args(**parameters):
    out = ["--ros-args", "--params-file", str(POC)]
    for name, value in parameters.items():
        out += ["-p", f"{name}:={value}"]
    return out


class Rig:
    """Processes of a run plus the operator's node, which a thread of its own spins."""

    def __init__(self, rclpy, log_path):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        self.rclpy, self.log_path, self.log = rclpy, Path(log_path), open(log_path, "w")
        self.procs, self.states, self.stops, self.joints = {}, [], [], []
        self.node = rclpy.create_node("operator")
        self.node.create_subscription(JointState, JOINT_STATES_TOPIC, self.on_joints, 100)
        self.node.create_subscription(String, STATE_TOPIC, lambda m: self.states.append((time.monotonic(), m.data)),
                                      QoSProfile(depth=50, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.node.create_subscription(String, STOP_TOPIC, lambda m: self.stops.append(m.data), 10)
        self.stop_pub, self.String, self.Trigger = self.node.create_publisher(String, STOP_TOPIC, 10), String, Trigger
        self.services = {name: self.node.create_client(Trigger, name) for name in (START_SERVICE, RESET_SERVICE)}
        self.spinner = threading.Thread(target=self.spin, daemon=True)
        self.spinner.start()

    def spin(self):
        try:
            self.rclpy.spin(self.node)
        except Exception:                                      # the context is gone: the test is over
            pass

    def on_joints(self, msg):
        if set(JOINTS) <= set(msg.name):
            self.joints.append((time.monotonic(), [msg.position[msg.name.index(j)] for j in JOINTS]))

    def run(self, name, command):
        self.procs[name] = start(command, stdout=self.log, stderr=subprocess.STDOUT)

    def scenario(self, name="scenario", **parameters):
        self.run(name, [sys.executable, "-c", FAST, *ros_args(**parameters)])

    def end(self, name):
        stop(self.procs.pop(name))

    def close(self):
        for name in reversed(list(self.procs)):
            self.end(name)
        self.rclpy.try_shutdown()
        self.spinner.join(5)
        self.log.close()

    # --- the operator

    def call(self, name, timeout=30.0):
        """(success, message) of START_SERVICE or RESET_SERVICE."""
        assert self.services[name].wait_for_service(timeout_sec=30), f"{name} is not there"
        future, done = self.services[name].call_async(self.Trigger.Request()), threading.Event()
        future.add_done_callback(lambda _: done.set())
        assert done.wait(timeout), f"{name} does not answer"
        return future.result().success, future.result().message

    def start(self):
        ok, message = self.call(START_SERVICE)
        assert ok, message

    def start_when_ready(self, timeout=60.0):
        """The first start: refused until every node has found the others."""
        end = time.monotonic() + timeout
        while True:
            ok, message = self.call(START_SERVICE)
            if ok:
                return
            assert time.monotonic() < end, message
            time.sleep(0.5)

    def reset(self):
        ok, message = self.call(RESET_SERVICE)
        assert ok, message

    def refused(self, reason, timeout=15.0):
        """The start is refused with this reason, and the state stays. Asks again meanwhile: the scenario may discover a node that
        was just started later than this one does, but no start may ever be accepted."""
        before, end = self.states[-1][1], time.monotonic() + timeout
        while True:
            ok, message = self.call(START_SERVICE)
            assert not ok and self.states[-1][1] == before, message
            if reason in message:
                return
            assert time.monotonic() < end, message
            time.sleep(0.3)

    def stopped_after(self, reason):
        """Publish a stop once; returns the seconds until the state says so."""
        t = time.monotonic()
        self.stop_pub.publish(self.String(data=reason))
        assert reason in self.wait_for(STOPPED, 5)
        return self.states[-1][0] - t

    @property
    def state(self):
        return parse_state(self.states[-1][1])[0] if self.states else None

    def wait_for(self, text, timeout):
        """Wait until the state starts with `text`; returns its full text. Fails at once when the run stops instead."""
        end = time.monotonic() + timeout
        while not (self.states and self.states[-1][1].startswith(text)):
            assert time.monotonic() < end, f"no {text} within {timeout} s, state {self.states[-1:]}"
            assert text.startswith(STOPPED) or self.state != STOPPED, self.states[-1][1]
            time.sleep(0.02)
        return self.states[-1][1]

    def wait_until(self, condition, timeout=20.0):
        end = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < end and self.state != STOPPED, f"state {self.states[-1:]}"
            time.sleep(0.01)

    # --- the arm

    @property
    def q(self):
        return np.array(self.joints[-1][1])

    def moved_since(self, t):
        q = np.array([q for s, q in list(self.joints) if s >= t])
        return np.abs(q - q[0]).max()

    def rest_after(self, t):
        """Seconds from t until the last motion of the arm; waits 1 s to see it."""
        time.sleep(1.0)
        track = list(self.joints)
        s, q = np.array([x for x, _ in track]), np.array([x for _, x in track])
        moving = s[1:][np.abs(np.diff(q, axis=0)).max(axis=1) > 1e-6]
        assert s[-1] - moving[-1] > 0.4, "the arm still moves"
        return max(0.0, moving[-1] - t)

    def bring_home(self, seconds=4):
        """Fake hardware starts with every joint at 0, the blade in the stand."""
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient
        from trajectory_msgs.msg import JointTrajectoryPoint
        client = ActionClient(self.node, FollowJointTrajectory, TRAJECTORY_ACTION)
        assert client.wait_for_server(120)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        goal.trajectory.points = [JointTrajectoryPoint(positions=HOME, time_from_start=Duration(sec=seconds))]
        end = time.monotonic() + 60
        while not (self.joints and np.abs(self.q - HOME).max() < 0.01):        # refused until the controller is active
            assert time.monotonic() < end, "the arm did not come home"
            client.send_goal_async(goal)
            time.sleep(seconds + 1.5)

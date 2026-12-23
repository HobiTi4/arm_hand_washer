"""run_recorder: writes every wiping run to its own folder (format: run_log.py). It only listens.

A run begins with the first state in MOVING_STATES and ends with DONE, STOPPED or IDLE. Samples are recorded while the
arm may move and for TAIL seconds after the end, so the record shows whether the arm really stopped. press_depth,
coverage and notes come from the WAIT_CONFIRM state (run_log.format_plan). Start the node with the parameter file of the
run (config/poc.yaml): all parameters it gets are stored with the run. Runs go to `runs_dir`/<date_time>, by default
<ROS log directory>/wipe_runs, which is on the host with docker/compose.yaml (ros_ws/log/ros/wipe_runs).
"""
from datetime import datetime
import os
import re
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import WrenchStamped
from rclpy.executors import ExternalShutdownException
from rclpy.logging import get_logging_directory
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.contact_force import JOINTS
from window_washer.run_log import INTERRUPTED, RunWriter, parse_plan, window_to_dict
from window_washer.topics import (DONE, FORCE_TRUE_TOPIC, IDLE, JOINT_STATES_TOPIC, LANE, MOVING_STATES, STATE_TOPIC,
                                  STOP_TOPIC, STOPPED, TRANSFER, WAIT_CONFIRM, WRENCH_TOPIC, parse_state)
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg

TAIL = 1.0                     # [s] recorded after the end of a run
FORCE_MAX_AGE = 0.2            # [s] an older force value counts as unknown


class RunRecorder(Node):
    def __init__(self):
        super().__init__("run_recorder", automatically_declare_parameters_from_overrides=True)
        if not self.has_parameter("runs_dir"):
            self.declare_parameter("runs_dir", str(get_logging_directory() / "wipe_runs"))
        self.model = os.path.join(get_package_share_directory("window_washer_description"), "mjcf", "xarm7_tool.xml")
        self.run = None                                        # RunWriter of the run that is going on
        self.state, self.lane = IDLE, -1
        self.before = []                                       # (time, text) of the states since the last run
        self.plan, self.window = parse_plan(""), None
        self.end_timer = None
        self.force = {}                                        # topic -> (value, time of arrival)
        self.create_subscription(JointState, JOINT_STATES_TOPIC, self.on_joint_states, 100)
        self.create_subscription(WrenchStamped, WRENCH_TOPIC, lambda m: self.on_force(WRENCH_TOPIC, m.wrench.force.z), 10)
        self.create_subscription(Float64, FORCE_TRUE_TOPIC, lambda m: self.on_force(FORCE_TRUE_TOPIC, m.data), 10)
        self.create_subscription(WindowMsg, WINDOW_TOPIC, self.on_window, WINDOW_QOS)
        self.create_subscription(String, STOP_TOPIC, self.on_stop, 10)
        # latched like WINDOW_QOS, but with a queue: states can follow each other quickly and none may be lost
        self.create_subscription(String, STATE_TOPIC, self.on_state,
                                 QoSProfile(depth=50, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.get_logger().info(f"waiting for a run on {STATE_TOPIC}, runs go to {self.get_parameter('runs_dir').value}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def begin(self):
        now = datetime.now()
        folder = os.path.join(self.get_parameter("runs_dir").value, now.strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3])
        parameters = {name: p.value for name, p in self.get_parameters_by_prefix("").items()}
        self.t0, self.t = self.now(), -np.inf
        self.run = RunWriter(folder, self.plan, self.window, parameters, now.astimezone().isoformat(" ", "seconds"),
                             [(t - self.t0, text) for t, text in self.before])
        self.result, self.reasons = None, []
        self.get_logger().info(f"recording {folder}")

    def finish(self):
        """Write the run that is being recorded, if there is one. Works without a ROS context (Ctrl-C)."""
        if self.end_timer is not None:
            self.destroy_timer(self.end_timer)
            self.end_timer = None
        if self.run is not None:
            run, self.run = self.run, None
            self.before, self.plan = [], parse_plan("")
            run.finish(self.result or INTERRUPTED, self.reasons if self.result else [*self.reasons, "the recorder was closed"],
                       self.model)
            print(f"run_recorder: {run.folder}: {run.info['result']} {'; '.join(run.info['reasons'])}", flush=True)

    def on_state(self, msg):
        if self.end_timer is not None:
            self.finish()                                      # something new begins within the tail of the last run
        self.state, detail = parse_state(msg.data)
        index = re.match(r"\d+", detail)
        self.lane = int(index[0]) if self.state == LANE and index else -1
        if self.state == WAIT_CONFIRM:
            self.plan = parse_plan(detail)
            if self.plan["press_depth"] is None:
                self.get_logger().warn(f"no press_depth in '{msg.data}', see run_log.format_plan")
        over = self.state in (DONE, STOPPED, IDLE)
        if self.run is None:
            self.before = [] if over else [*self.before, (self.now(), msg.data)]
            if self.state in MOVING_STATES:
                self.begin()
            return
        self.run.info["plan"] = self.plan
        self.run.event(self.now() - self.t0, msg.data)
        if over:
            self.result = self.state
            self.add_reason(detail)
            self.end_timer = self.create_timer(TAIL, self.finish)

    def on_stop(self, msg):
        if self.run is not None and self.add_reason(msg.data):
            self.run.event(self.now() - self.t0, f"{STOP_TOPIC}: {msg.data}")

    def add_reason(self, text):
        """Senders repeat a stop at 10 Hz, perhaps with changing numbers: keep each text once and only the first few."""
        new = bool(text) and text not in self.reasons and len(self.reasons) < 10
        if new:
            self.reasons.append(text)
        return new

    def on_window(self, msg):
        try:
            window = from_msg(msg)
        except ValueError as e:
            self.get_logger().error(f"{WINDOW_TOPIC} ignored: {e}")
            return
        self.window = window
        if self.run is not None:
            if self.state in (TRANSFER, LANE):                 # the plan was made for the earlier one: keep that
                self.run.event(self.now() - self.t0, f"{WINDOW_TOPIC}: another window during the run")
            else:
                self.run.info["window"] = window_to_dict(window)
                self.run.save()

    def on_force(self, topic, value):
        self.force[topic] = (value, time.monotonic())

    def fresh_force(self, topic):
        value, when = self.force.get(topic, (np.nan, -np.inf))
        return value if time.monotonic() - when < FORCE_MAX_AGE else np.nan

    def on_joint_states(self, msg):
        recording = self.run is not None and (self.state in MOVING_STATES or self.end_timer is not None)
        if not recording or not set(JOINTS) <= set(msg.name) or len(msg.position) != len(msg.name):
            return
        t = (msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec or self.now()) - self.t0
        if t <= self.t:                                        # a repeated or late message
            return
        self.t = t
        sel = [msg.name.index(j) for j in JOINTS]
        pick = lambda x: np.asarray(x)[sel] if len(x) == len(msg.name) else None
        self.run.add(t, pick(msg.position), pick(msg.velocity), pick(msg.effort),
                     self.fresh_force(WRENCH_TOPIC), self.fresh_force(FORCE_TRUE_TOPIC), self.lane)


def main():
    rclpy.init()
    node = RunRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.finish()
        node.destroy_node()
        rclpy.try_shutdown()

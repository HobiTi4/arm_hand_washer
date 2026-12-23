"""run_recorder: writes every wiping run to its own folder (format: run_log.py). It only listens.

A run is recorded while STATE_TOPIC says that one is going on (run_log.is_active), plus TAIL seconds after it, so the
record shows whether the arm really stopped. Start the node with the parameter file of the run (config/poc.yaml): all
parameters it gets are stored with the run; press_depth is required. Runs go to `runs_dir`/<date_time>, by default
<ROS log directory>/wipe_runs, which is on the host with docker/compose.yaml (ros_ws/log/ros/wipe_runs).
"""
from datetime import datetime
import os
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
from window_washer.contact_monitor import WRENCH_TOPIC
from window_washer.run_log import RunWriter, is_active, state_word
from window_washer.topics import FORCE_TRUE_TOPIC, JOINT_STATES_TOPIC, STATE_TOPIC, STOP_TOPIC
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg

TAIL = 1.0                     # [s] recorded after the end of a run
FORCE_MAX_AGE = 0.2            # [s] an older force value counts as unknown


class RunRecorder(Node):
    def __init__(self):
        super().__init__("run_recorder", automatically_declare_parameters_from_overrides=True)
        if not self.has_parameter("press_depth"):
            raise SystemExit("run_recorder: no press_depth; start it with the parameter file of the run (--params-file poc.yaml)")
        if not self.has_parameter("runs_dir"):
            self.declare_parameter("runs_dir", str(get_logging_directory() / "wipe_runs"))
        self.model = os.path.join(get_package_share_directory("window_washer_description"), "mjcf", "xarm7_tool.xml")
        self.run = self.window = self.end_timer = None
        self.force = {}                                        # topic -> (value, time of arrival)
        self.create_subscription(JointState, JOINT_STATES_TOPIC, self.on_joint_states, 100)
        self.create_subscription(WrenchStamped, WRENCH_TOPIC, lambda m: self.on_force(WRENCH_TOPIC, m.wrench.force.z), 10)
        self.create_subscription(Float64, FORCE_TRUE_TOPIC, lambda m: self.on_force(FORCE_TRUE_TOPIC, m.data), 10)
        self.create_subscription(WindowMsg, WINDOW_TOPIC, self.on_window, WINDOW_QOS)
        self.create_subscription(String, STOP_TOPIC, self.on_stop, 10)
        self.create_subscription(String, STATE_TOPIC, self.on_state,
                                 QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.get_logger().info(f"waiting for a run on {STATE_TOPIC}, runs go to {self.get_parameter('runs_dir').value}")

    def begin(self):
        now = datetime.now()
        folder = os.path.join(self.get_parameter("runs_dir").value, now.strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3])
        parameters = {name: p.value for name, p in self.get_parameters_by_prefix("").items()}
        self.run = RunWriter(folder, parameters["press_depth"], parameters, self.window, now.isoformat(" ", "seconds"))
        self.result, self.reasons, self.t0, self.t = None, [], None, -1.0
        self.get_logger().info(f"recording {folder}")

    def finish(self):
        """Write the run that is being recorded, if there is one. Works without a ROS context (Ctrl-C)."""
        if self.end_timer is not None:
            self.destroy_timer(self.end_timer)
            self.end_timer = None
        if self.run is not None:
            run, self.run = self.run, None
            run.finish(self.result or "interrupted", self.reasons or ([] if self.result else ["the recorder was closed"]),
                       self.model)
            print(f"run_recorder: {run.folder}: {run.info['result']} {'; '.join(run.info['reasons'])}", flush=True)

    def on_state(self, msg):
        if is_active(msg.data):
            if self.result_known():
                self.finish()                                  # the next run began within the tail of the last one
            if self.run is None:
                self.begin()
            self.run.event(msg.data)
        elif self.run is not None and not self.result_known():
            self.run.event(msg.data)
            self.result = state_word(msg.data) or "ended"
            self.add_reason(msg.data.partition(":")[2].strip())
            self.end_timer = self.create_timer(TAIL, self.finish)

    def result_known(self):
        return self.run is not None and self.result is not None

    def on_stop(self, msg):
        if self.run is not None:
            self.run.event(f"stop: {msg.data}")
            self.add_reason(msg.data)

    def add_reason(self, text):
        if text and text not in self.reasons:
            self.reasons.append(text)

    def on_window(self, msg):
        self.window = from_msg(msg)
        if self.run is not None:
            if self.run.info["window"] is None:
                self.run.set_window(self.window)
            else:                                              # the plan was made for the first one: keep that
                self.run.event("another window was published during the run")

    def on_force(self, topic, value):
        self.force[topic] = (value, time.monotonic())

    def fresh_force(self, topic):
        value, when = self.force.get(topic, (np.nan, 0.0))
        return value if time.monotonic() - when < FORCE_MAX_AGE else np.nan

    def on_joint_states(self, msg):
        if self.run is None or not set(JOINTS) <= set(msg.name):
            return
        stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec or self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = stamp
        t = stamp - self.t0
        if t <= self.t:                                        # a repeated or late message
            return
        self.t = t
        sel = [msg.name.index(j) for j in JOINTS]
        pick = lambda x: np.asarray(x)[sel] if len(x) == len(msg.name) else None
        self.run.add(t, pick(msg.position), pick(msg.velocity), pick(msg.effort),
                     self.fresh_force(WRENCH_TOPIC), self.fresh_force(FORCE_TRUE_TOPIC))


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

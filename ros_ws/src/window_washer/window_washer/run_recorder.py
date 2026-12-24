"""run_recorder: writes every wiping run to its own folder (format: run_log.py). It only listens.

A run begins with the first state after IDLE, DONE or STOPPED and ends TAIL seconds after the next of them, so the record
shows whether the arm really stopped, and also whether it moved while it had to wait. press_depth, coverage and notes come
from the WAIT_CONFIRM state (run_log.format_plan). Start the node with the parameter file of the run (config/poc.yaml): all
parameters it gets are stored with the run. Runs go to `runs_dir`/<date_time>, by default <ROS log directory>/wipe_runs,
which is on the host with docker/compose.yaml (ros_ws/log/ros/wipe_runs).
"""
from datetime import datetime
import os
import tempfile
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import WrenchStamped
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.logging import get_logging_directory
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.contact_force import JOINTS
from window_washer.run_log import END_STATES, INTERRUPTED, RunWriter, steady_time, window_to_dict
from window_washer.topics import (FORCE_TRUE_TOPIC, JOINT_STATES_TOPIC, PLANNING, SEARCHING, STATE_TOPIC, STOP_TOPIC, STOPPED,
                                  WAIT_CONFIRM, WRENCH_TOPIC, parse_state)
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg

TAIL = 1.0                     # [s] recorded after the end of a run


def header_stamp(msg):
    """Wall clock time in the header [s], now if the sender left it empty."""
    return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec or time.time()


class RunRecorder(Node):
    def __init__(self):
        super().__init__("run_recorder", automatically_declare_parameters_from_overrides=True)
        if not self.has_parameter("runs_dir"):
            self.declare_parameter("runs_dir", str(get_logging_directory() / "wipe_runs"))
        self.runs_dir = self.get_parameter("runs_dir").value
        os.makedirs(self.runs_dir, exist_ok=True)
        tempfile.TemporaryFile(dir=self.runs_dir).close()      # a folder that cannot be written fails now, not in the run
        self.model = os.path.join(get_package_share_directory("window_washer_description"), "mjcf", "xarm7_tool.xml")
        self.run = self.window = self.end_timer = None         # run: RunWriter of the run that is going on
        self.state = ""
        self.create_subscription(JointState, JOINT_STATES_TOPIC, self.on_joint_states, 100)
        self.create_subscription(WrenchStamped, WRENCH_TOPIC, self.on_wrench, 100)
        self.create_subscription(Float64, FORCE_TRUE_TOPIC, self.on_force_true, 100)
        self.create_subscription(WindowMsg, WINDOW_TOPIC, self.on_window, WINDOW_QOS)
        self.create_subscription(String, STOP_TOPIC, self.on_stop, 10)
        # latched like WINDOW_QOS, but with a queue: states can follow each other quickly and none may be lost
        self.create_subscription(String, STATE_TOPIC, self.on_state,
                                 QoSProfile(depth=50, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.get_logger().info(f"waiting for a run on {STATE_TOPIC}, runs go to {self.runs_dir}")

    def begin(self, t0):
        now = datetime.now()
        folder = os.path.join(self.runs_dir, now.strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3])
        parameters = {name: p.value for name, p in self.get_parameters_by_prefix("").items()}
        self.t0, self.result, self.reasons = t0, None, []
        self.run = RunWriter(folder, self.window, parameters, now.astimezone().isoformat(" ", "seconds"))
        self.get_logger().info(f"recording {folder}")

    def finish(self):
        """Write the run that is being recorded, if there is one. Works without a ROS context (Ctrl-C)."""
        if self.end_timer is not None:
            self.destroy_timer(self.end_timer)
            self.end_timer = None
        if self.run is not None:
            run, self.run = self.run, None
            run.finish(self.result or INTERRUPTED, self.reasons if self.result else [*self.reasons, "the recorder was closed"],
                       self.model)
            print(f"run_recorder: {run.folder}: {run.info['result']} {'; '.join(run.info['reasons'])}", flush=True)

    def since_start(self, stamp):
        """Time in the run [s] of a message with this wall clock stamp."""
        return steady_time(stamp, time.time(), time.monotonic()) - self.t0

    def on_state(self, msg, message_info):
        stamp = 1e-9 * message_info["source_timestamp"]
        state, detail = parse_state(msg.data)
        over = state in END_STATES
        if self.end_timer is not None and not over:
            self.finish()                                      # the next run begins within the tail of the last one
        if self.run is None:
            if over:
                return
            self.begin(steady_time(stamp, time.time(), time.monotonic()))
        self.state = state
        self.run.event(self.since_start(stamp), msg.data)
        if state == WAIT_CONFIRM and self.run.info["plan"]["press_depth"] is None:
            self.get_logger().warn(f"no press_depth in '{msg.data}', see run_log.format_plan")
        if over:
            if self.result is None or state == STOPPED:        # a stop right after DONE is the result
                self.result = state
            self.add_reason(detail)
            if self.end_timer is None:
                self.end_timer = self.create_timer(TAIL, self.finish, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_stop(self, msg, message_info):
        if self.run is not None and self.add_reason(msg.data):
            self.run.event(self.since_start(1e-9 * message_info["source_timestamp"]), f"{STOP_TOPIC}: {msg.data}")

    def add_reason(self, text):
        """Senders repeat a stop at 10 Hz, perhaps with changing numbers: keep each text once and only the first few."""
        new = bool(text) and text not in self.reasons and len(self.reasons) < 10
        if new:
            self.reasons.append(text)
        return new

    def on_window(self, msg):
        try:
            self.window = from_msg(msg)
        except ValueError as e:
            self.get_logger().error(f"{WINDOW_TOPIC} ignored: {e}")
            return
        if self.run is None or self.run.info["window"] == window_to_dict(self.window):
            return
        if self.run.info["window"] is None or self.state in (SEARCHING, PLANNING):
            self.run.info["window"] = window_to_dict(self.window)
            self.run.save()
        else:                                                  # the plan was made for the earlier one: keep that
            self.run.event(self.since_start(time.time()), f"{WINDOW_TOPIC}: another window during the run")

    def on_wrench(self, msg):
        if self.run is not None:
            self.run.add_force("force_est", self.since_start(header_stamp(msg)), msg.wrench.force.z)

    def on_force_true(self, msg, message_info):
        if self.run is not None:
            self.run.add_force("force_true", self.since_start(1e-9 * message_info["source_timestamp"]), msg.data)

    def on_joint_states(self, msg):
        if self.run is None or not set(JOINTS) <= set(msg.name) or len(msg.position) != len(msg.name):
            return
        sel = [msg.name.index(j) for j in JOINTS]
        pick = lambda x: np.asarray(x)[sel] if len(x) == len(msg.name) else None
        stamp = header_stamp(msg)
        self.run.add(self.since_start(stamp), pick(msg.position), pick(msg.velocity), pick(msg.effort), stamp)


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

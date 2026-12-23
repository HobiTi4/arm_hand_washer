"""window_gate: turns the many noisy results of perception (/window_raw) into one trusted /window.

Every result is transformed to link_base with the TF at its time stamp and checked for plausibility; when enough recent
results agree, their average is published on /window, once. Later results never change it: the window must not move during
a run. The service /window_gate/search starts a new search; until it succeeds /window keeps the old window, so whoever
waits for the new one compares header.stamp (= the time of publication).
"""
import time
from collections import deque
from dataclasses import fields

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.topics import WINDOW_RAW_TOPIC, WINDOW_SEARCH_SERVICE
from window_washer.window import matrix_from_quat_xyzw
from window_washer.window_filter import BASE_FRAME, WindowFilter, WindowLimits, check_window, describe, transform_window
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg, to_msg

TF_WAIT = 0.5           # [s] the transform of a result may arrive this much later than the result
SILENCE = 5.0           # [s] without any result before the log says so


def window_limits(node):
    """WindowLimits from the node's parameters window_<name> (config/poc.yaml)."""
    return WindowLimits(**{f.name: node.declare_parameter(f"window_{f.name}", f.default).value for f in fields(WindowLimits)})


def other_window_sources(node):
    """Names of the other nodes that publish /window. There must be none: every latched publisher keeps its own window,
    and a node that subscribes later would get them in random order."""
    names = [i.node_name for i in node.get_publishers_info_by_topic(WINDOW_TOPIC)]
    if any(p.topic_name == WINDOW_TOPIC for p in node.publishers) and node.get_name() in names:
        names.remove(node.get_name())                       # the node's own publisher; a namesake still counts
    return names


def report_other_sources(node):
    """Timer callback of a node that has published /window: discovery takes seconds, a second source may appear later."""
    others = other_window_sources(node)
    if others:
        node.get_logger().error(f"DO NOT START: {', '.join(others)} publishes {WINDOW_TOPIC} as well, it is unclear which "
                                "window is used. Stop one of the nodes and restart the others")


class WindowGate(Node):
    def __init__(self):
        super().__init__("window_gate")
        self.limits = window_limits(self)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.pub = None                                 # created with the first window, see other_window_sources
        self.pending = deque(maxlen=50)                 # (arrival time, message), waiting for their transform
        self.start_search()
        self.create_subscription(WindowMsg, WINDOW_RAW_TOPIC, self.on_raw, qos_profile_sensor_data)
        self.create_service(Trigger, WINDOW_SEARCH_SERVICE, self.on_search)
        self.create_timer(0.05, self.process)

    def start_search(self):
        self.filter = WindowFilter(self.limits)         # None: the window is found, results are ignored
        self.pending.clear()
        self.rejected, self.last_raw = 0, time.monotonic()
        self.get_logger().info(f"searching: {self.limits.results} results on {WINDOW_RAW_TOPIC} are needed")

    def on_search(self, _request, response):
        self.start_search()
        response.success = True
        response.message = f"searching; {WINDOW_TOPIC} keeps the previous window until a new one is found"
        return response

    def on_raw(self, msg):
        if self.filter is not None:
            self.last_raw = time.monotonic()
            self.pending.append((self.last_raw, msg))

    def process(self):
        """Handle the waiting results in order; stop at one whose transform may still come."""
        while self.filter is not None and self.pending:
            arrival, msg = self.pending[0]
            try:
                window, reason = self.to_base(msg), None
            except TransformException as e:
                if time.monotonic() - arrival < TF_WAIT:
                    return
                window, reason = None, f"no transform to {BASE_FRAME} at its time stamp: {e}"
            except ValueError as e:
                window, reason = None, str(e)
            self.pending.popleft()
            reason = reason or check_window(window, self.limits)
            if reason:
                self.rejected += 1
                self.get_logger().warn(f"result rejected ({self.rejected} so far): {reason}", throttle_duration_sec=1.0)
                continue
            found = self.filter.add(window, arrival)
            if found is not None:
                self.publish(found)
            else:
                self.get_logger().info(f"no window yet: {self.filter.status}", throttle_duration_sec=2.0)
        if self.filter is not None and time.monotonic() - self.last_raw > SILENCE:
            self.get_logger().warn(f"nothing arrives on {WINDOW_RAW_TOPIC}: is perception running?",
                                   throttle_duration_sec=SILENCE)

    def to_base(self, msg):
        """The message as a Window in link_base. ValueError: the message is unusable; TransformException: no TF (yet)."""
        o, frame = msg.pose.orientation, msg.header.frame_id
        if not abs(np.linalg.norm([o.x, o.y, o.z, o.w]) - 1) < 0.01:          # also true for NaN
            raise ValueError("the orientation is not a unit quaternion")
        window = from_msg(msg)
        if frame == BASE_FRAME:
            return window
        if not frame or (msg.header.stamp.sec == 0 and msg.header.stamp.nanosec == 0):
            raise ValueError("no frame or no time stamp in the header")      # TF would take stamp 0 as "the latest"
        t = self.tf.lookup_transform(BASE_FRAME, frame, rclpy.time.Time.from_msg(msg.header.stamp)).transform
        q, p = t.rotation, t.translation
        return transform_window(window, matrix_from_quat_xyzw([q.x, q.y, q.z, q.w]), np.array([p.x, p.y, p.z]))

    def publish(self, window):
        others = other_window_sources(self)
        if others:
            self.get_logger().error(f"window found but NOT published: {', '.join(others)} already publishes {WINDOW_TOPIC}; "
                                    "stop it first", throttle_duration_sec=2.0)
            return
        if self.pub is None:
            self.pub = self.create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS)
            self.create_timer(2.0, lambda: report_other_sources(self))
        self.pub.publish(to_msg(window, self.get_clock().now().to_msg()))
        self.get_logger().info("\n  ".join([f"window found, published on {WINDOW_TOPIC} ({self.filter.status}; "
                                            f"{self.rejected} rejected)", *describe(window)]))
        self.filter = None


def main():
    rclpy.init()
    node = WindowGate()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

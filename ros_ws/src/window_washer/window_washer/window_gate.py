"""window_gate: turns the many noisy results of perception (/window_raw) into one trusted /window.

Implausible results are rejected with a reason in the log; when enough recent results agree, their average is published on
/window, once. Later results never change it: the window must not move during a run. The service NEW_SEARCH_SERVICE starts
a new search; until it succeeds /window keeps the old window, so whoever waits for the new one compares header.stamp (= the
time of publication).
"""
import time
from dataclasses import fields

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_srvs.srv import Trigger
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.topics import NEW_SEARCH_SERVICE, WINDOW_RAW_TOPIC
from window_washer.window_filter import BASE_FRAME, WindowFilter, WindowLimits, check_window, describe
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg, to_msg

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
        self.pub = None                                 # created with the first window, see other_window_sources
        self.start_search()
        self.create_subscription(WindowMsg, WINDOW_RAW_TOPIC, self.on_raw, qos_profile_sensor_data)
        self.create_service(Trigger, NEW_SEARCH_SERVICE, self.on_new_search)
        self.create_timer(SILENCE, self.report_silence)

    def start_search(self):
        self.filter = WindowFilter(self.limits)         # None: the window is found, results are ignored
        self.rejected, self.last_raw = 0, time.monotonic()
        self.get_logger().info(f"searching: at least {self.limits.results} results on {WINDOW_RAW_TOPIC} are needed")

    def on_new_search(self, _request, response):
        self.start_search()
        response.success = True
        response.message = f"searching; {WINDOW_TOPIC} keeps the previous window until a new one is found"
        return response

    def report_silence(self):
        if self.filter is not None and time.monotonic() - self.last_raw > SILENCE:
            self.get_logger().warn(f"nothing arrives on {WINDOW_RAW_TOPIC}: does perception see all four edges?")

    def on_raw(self, msg):
        if self.filter is None:
            return
        self.last_raw = time.monotonic()
        try:
            if msg.header.frame_id != BASE_FRAME:
                raise ValueError(f"frame_id '{msg.header.frame_id}', must be '{BASE_FRAME}'")
            window = from_msg(msg)                      # raises ValueError for impossible data
            reason = check_window(window, self.limits)
            if reason:
                raise ValueError(reason)
        except ValueError as e:
            self.rejected += 1
            self.get_logger().warn(f"result rejected ({self.rejected} so far): {e}", throttle_duration_sec=1.0)
            return
        found = self.filter.add(window, self.last_raw)
        if found is not None:
            self.publish(found)
        else:
            self.get_logger().info(f"no window yet: {self.filter.status}", throttle_duration_sec=2.0)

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

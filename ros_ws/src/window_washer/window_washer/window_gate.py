"""window_gate: turns the many noisy results of perception (/window_raw) into one trusted /window.

Implausible results are rejected with a reason in the log; when enough recent results agree, their average is published on
/window, once. Later results never change it: the window must not move during a run. The service NEW_SEARCH_SERVICE starts
a new search; until it succeeds /window keeps the old window, so whoever waits for the new one waits for a header.stamp (=
the time of publication) that differs from the old one. Results stamped before the start of the search do not count. While
the arm wipes (TRANSFER, LANE) no search can be started and nothing is published.

The wall clock may step by seconds (time sync of WSL): ages and timers use the steady clock, stamps get STAMP_TOLERANCE.
"""
import time
from dataclasses import fields

import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.topics import LANE, NEW_SEARCH_SERVICE, STATE_TOPIC, TRANSFER, WINDOW_RAW_TOPIC, parse_state
from window_washer.window_filter import BASE_FRAME, WindowFilter, WindowLimits, check_window, describe
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg, to_msg

SILENCE = 5.0           # [s] without any result before the log says so
STAMP_TOLERANCE = 5.0   # [s] a result may be stamped this much before the start of the search


def window_limits(node):
    """WindowLimits from the node's parameters window_<name> (config/poc.yaml); read once, so `ros2 param set` is refused."""
    fixed = ParameterDescriptor(read_only=True)
    return WindowLimits(**{f.name: node.declare_parameter(f"window_{f.name}", f.default, fixed).value
                           for f in fields(WindowLimits)})


def other_window_sources(node):
    """Names of the other nodes that publish /window. There must be none: every latched publisher keeps its own window,
    and a node that subscribes later would get them in random order."""
    names = [i.node_name for i in node.get_publishers_info_by_topic(WINDOW_TOPIC)]
    if any(p.topic_name == WINDOW_TOPIC for p in node.publishers) and node.get_name() in names:
        names.remove(node.get_name())                       # the node's own publisher; a namesake still counts
    return names


def steady_timer(node, period, callback):
    """A timer that a step of the wall clock does not stall."""
    return node.create_timer(period, callback, clock=Clock(clock_type=ClockType.STEADY_TIME))


def watch_other_sources(node):
    """For a node that has published /window: discovery takes seconds, a second source may appear later."""
    def check():
        others = other_window_sources(node)
        if others:
            node.get_logger().error(f"DO NOT START: {', '.join(others)} publishes {WINDOW_TOPIC} as well, it is unclear which "
                                    "window is used. Stop one of the nodes and restart the others")
    steady_timer(node, 2.0, check)


class WindowGate(Node):
    def __init__(self):
        super().__init__("window_gate")
        self.limits = window_limits(self)
        self.pub = None                                 # created with the first window, see other_window_sources
        self.state = ""                                 # of the run, as text; empty without a scenario
        self.start_search()
        self.create_subscription(WindowMsg, WINDOW_RAW_TOPIC, self.on_raw, qos_profile_sensor_data)
        self.create_subscription(String, STATE_TOPIC, self.on_state, WINDOW_QOS)
        self.create_service(Trigger, NEW_SEARCH_SERVICE, self.on_new_search)
        steady_timer(self, SILENCE, self.report_silence)

    def start_search(self):
        self.filter = WindowFilter(self.limits)         # None: the window is found, results are ignored
        self.rejected, self.last_raw = 0, time.monotonic()
        self.search_start = self.get_clock().now()
        self.get_logger().info(f"searching: at least {self.limits.results} results on {WINDOW_RAW_TOPIC} are needed")

    def on_state(self, msg):
        self.state = msg.data

    def wiping(self):
        return parse_state(self.state)[0] in (TRANSFER, LANE)

    def on_new_search(self, _request, response):
        if self.wiping():
            response.success = False
            response.message = f"refused: the arm is wiping ({self.state}), {WINDOW_TOPIC} must not change"
            return response
        self.start_search()
        response.success = True
        response.message = f"searching; {WINDOW_TOPIC} keeps the previous window until a new one is found"
        return response

    def report_silence(self):
        if self.filter is not None and time.monotonic() - self.last_raw > SILENCE:
            self.get_logger().warn(f"nothing arrives on {WINDOW_RAW_TOPIC}: does perception see all four edges?")

    def on_raw(self, msg):
        if self.filter is None or self.wiping():
            return
        self.last_raw = time.monotonic()
        try:
            if msg.header.frame_id != BASE_FRAME:
                raise ValueError(f"frame_id '{msg.header.frame_id}', must be '{BASE_FRAME}'")
            age = (self.search_start - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9
            if age > STAMP_TOLERANCE:
                raise ValueError(f"its time stamp is {age:.1f} s older than the start of this search")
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
            watch_other_sources(self)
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

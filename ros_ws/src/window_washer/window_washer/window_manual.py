"""window_manual: the window measured by hand with a tape, published on /window once (latched). The fallback when the
camera does not work. The measurements are the parameters manual_* (config/poc.yaml or -p on the command line); the node
prints the resulting corners in words and must keep running, otherwise nodes started later do not get the window.
All parameters are required: ROS drops a mistyped name silently, and the default of the right one would be used.
"""
import math
import time

import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.window_filter import check_window, describe, window_from_measurements
from window_washer.window_gate import other_window_sources, watch_other_sources, window_limits
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg

NUMBERS = ("distance", "width", "height", "center_height", "offset_left", "yaw_deg", "tilt_deg")
DISCOVERY = 6.0         # [s] to find other nodes; it took up to 2.8 s on a busy laptop


class WindowManual(Node):
    def __init__(self):
        super().__init__("window_manual")

    def read_window(self):
        """The window from the parameters. ValueError with the reason if one is missing or it is not plausible."""
        # any type: accept 1 as well as 1.0; read only: /window does not follow a later `ros2 param set`
        descriptor = ParameterDescriptor(dynamic_typing=True, read_only=True)
        kind = self.declare_parameter("manual_kind", "", descriptor).value
        values, bad = {}, [] if kind else ["manual_kind (window or board)"]
        for name in NUMBERS:
            value = self.declare_parameter(f"manual_{name}", math.nan, descriptor).value
            try:
                values[name] = float(value)
            except (TypeError, ValueError):
                values[name] = math.nan
            if not math.isfinite(values[name]):
                bad.append(f"manual_{name}")
        if bad:
            raise ValueError(f"not set or not a number: {', '.join(bad)}")
        window = window_from_measurements(kind, **values)
        reason = check_window(window, window_limits(self))
        if reason:
            raise ValueError(f"{reason}. All lengths are in metres")
        return window

    def publish(self, window):
        self.get_logger().info(f"checking that nothing else publishes {WINDOW_TOPIC} ...")
        end = time.monotonic() + DISCOVERY
        while time.monotonic() < end:
            others = other_window_sources(self)
            if others:
                raise ValueError(f"{', '.join(others)} already publishes {WINDOW_TOPIC}; stop it first")
            time.sleep(0.1)
        self.pub = self.create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS)
        self.pub.publish(to_msg(window, self.get_clock().now().to_msg()))
        watch_other_sources(self)
        self.get_logger().info("\n  ".join([f"published on {WINDOW_TOPIC} from the manual measurements:", *describe(window),
                                            "CHECK these numbers with a tape measure before the arm moves. Keep this node running."]))


def main():
    rclpy.init()
    node = WindowManual()
    try:
        node.publish(node.read_window())
        rclpy.spin(node)
    except ValueError as e:
        node.get_logger().fatal(f"NOTHING published: {e}")
        return 1
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0

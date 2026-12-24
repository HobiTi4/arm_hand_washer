"""Node window_source: publishes the simulated window (ground truth from a yaml file), optionally with a known error.

In simulation it stands in for perception, which publishes the window on the same topic on the real arm.
"""
import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.window import Window
from window_washer.window_error import apply_error
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg

ERROR_PARAMS = ("normal_offset", "offset_x", "offset_y", "tilt_deg", "tilt_axis_deg")


class WindowSource(Node):
    def __init__(self):
        super().__init__("window_source")
        default_file = os.path.join(get_package_share_directory("window_washer_description"), "config", "window_sim.yaml")
        path = self.declare_parameter("window_file", default_file).value
        error = {name: float(self.declare_parameter(name, 0.0).value) for name in ERROR_PARAMS}
        window = apply_error(Window.from_yaml(path), **error)
        self.pub = self.create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS)
        self.pub.publish(to_msg(window, self.get_clock().now().to_msg()))
        self.get_logger().info(
            f"Published {WINDOW_TOPIC} from {path} with error {error}: centre {window.position.round(4).tolist()}, "
            f"normal {window.normal.round(4).tolist()}, {window.width} x {window.height} m in {window.frame_id}")


def main():
    rclpy.init()
    node = WindowSource()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

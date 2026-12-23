"""window_washer_msgs/Window <-> Window (needs the built messages: runs under colcon test)."""
import numpy as np
from builtin_interfaces.msg import Time
from rclpy.qos import DurabilityPolicy, ReliabilityPolicy

from window_washer.window import Window
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg, to_msg


def test_round_trip():
    a = np.array([0.2, -0.4, 0.9]) / np.linalg.norm([0.2, -0.4, 0.9])
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(1.1) * K + (1 - np.cos(1.1)) * K @ K
    win = Window(np.array([0.55, 0.01, 0.45]), R, 0.8, 1.0, "camera_link", "board")   # not the defaults: a lost field shows
    msg = to_msg(win, Time(sec=5, nanosec=7))
    assert msg.header.frame_id == "camera_link" and msg.header.stamp.sec == 5
    back = from_msg(msg)
    assert np.allclose(back.position, win.position) and np.allclose(back.rotation, win.rotation)
    assert (back.width, back.height, back.frame_id, back.kind) == (0.8, 1.0, "camera_link", "board")
    msg.kind = ""                                    # a publisher that does not know the kind
    assert from_msg(msg).kind == "window"


def test_topic_is_latched():
    assert WINDOW_TOPIC == "/window"
    assert WINDOW_QOS.durability == DurabilityPolicy.TRANSIENT_LOCAL
    assert WINDOW_QOS.reliability == ReliabilityPolicy.RELIABLE

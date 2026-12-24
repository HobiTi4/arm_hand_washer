"""window_washer_msgs/Window <-> Window, and how the window is published (topic name and QoS)."""
import numpy as np
from geometry_msgs.msg import Point, Pose, Quaternion
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.window import Window, matrix_from_quat_xyzw, quat_xyzw_from_matrix

WINDOW_TOPIC = "/window"
# Reliable + transient local: a node that starts later still gets the last window.
WINDOW_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def to_msg(window, stamp=None):
    """Window -> window_washer_msgs/Window; `stamp` is a builtin_interfaces/Time (default: zero)."""
    msg = WindowMsg()
    msg.header.frame_id = window.frame_id
    if stamp is not None:
        msg.header.stamp = stamp
    x, y, z, w = quat_xyzw_from_matrix(window.rotation)
    msg.pose = Pose(position=Point(x=float(window.position[0]), y=float(window.position[1]), z=float(window.position[2])),
                    orientation=Quaternion(x=float(x), y=float(y), z=float(z), w=float(w)))
    msg.width, msg.height, msg.kind = float(window.width), float(window.height), window.kind
    return msg


def from_msg(msg):
    """window_washer_msgs/Window -> Window."""
    p, o = msg.pose.position, msg.pose.orientation
    return Window(np.array([p.x, p.y, p.z]), matrix_from_quat_xyzw([o.x, o.y, o.z, o.w]),
                  msg.width, msg.height, msg.header.frame_id, msg.kind or "window")

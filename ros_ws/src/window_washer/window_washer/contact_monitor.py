"""contact_monitor: contact wrench at the TCP estimated from the joint efforts. Monitor only: it commands nothing.

Subscribes /joint_states (joint1..joint7 positions + efforts), publishes geometry_msgs/WrenchStamped on
/contact_wrench_estimate (the wrench the tool applies to the glass, in the TCP frame; force.z = normal force) and
logs the mean normal force every `log_period` seconds. The arm + tool model is the generated MuJoCo model.
"""
import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Vector3, Wrench, WrenchStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState

from window_washer.contact_force import JOINTS, ArmModel, normal_force
from window_washer.topics import WRENCH_TOPIC


class ContactMonitor(Node):
    def __init__(self):
        super().__init__("contact_monitor")
        share = get_package_share_directory("window_washer_description")
        model_path = self.declare_parameter("model_path", os.path.join(share, "mjcf", "xarm7_tool.xml")).value
        # link_tcp (xarm_ros2) is the same frame as tool_tcp (MJCF), in which ArmModel computes the wrench
        self.frame_id = self.declare_parameter("frame_id", "link_tcp").value
        self.damping = self.declare_parameter("damping", 1e-3).value
        self.log_period = self.declare_parameter("log_period", 1.0).value
        self.model = ArmModel(model_path)
        self.pub = self.create_publisher(WrenchStamped, WRENCH_TOPIC, 10)
        self.create_subscription(JointState, "/joint_states", self.on_joint_states, 10)
        self.forces, self.last_log = [], self.get_clock().now()
        self.get_logger().info(f"model {model_path}, publishing {WRENCH_TOPIC} in {self.frame_id}")

    def on_joint_states(self, msg):
        def joints(values):
            """joint1..7 of a JointState field, NaN if missing (fake hardware sends NaN efforts itself)."""
            by_name = dict(zip(msg.name, values, strict=True)) if len(values) == len(msg.name) else {}
            return np.array([by_name.get(j, np.nan) for j in JOINTS])

        q, tau, qd = joints(msg.position), joints(msg.effort), joints(msg.velocity)
        if not np.isfinite([q, tau]).all():
            self.get_logger().warn("joint_states without joint1..7 positions and efforts", throttle_duration_sec=5.0)
            return
        w = self.model.wrench(q, tau, qd if np.isfinite(qd).all() else None, self.damping)
        out = WrenchStamped()
        out.header.stamp, out.header.frame_id = msg.header.stamp, self.frame_id
        out.wrench = Wrench(force=Vector3(x=w[0], y=w[1], z=w[2]), torque=Vector3(x=w[3], y=w[4], z=w[5]))
        self.pub.publish(out)
        self.forces.append(normal_force(w))
        now = self.get_clock().now()
        if (now - self.last_log).nanoseconds * 1e-9 >= self.log_period:
            f = np.array(self.forces)
            self.get_logger().info(f"normal force {f.mean():.1f} N (min {f.min():.1f}, max {f.max():.1f}, n={len(f)})")
            self.forces, self.last_log = [], now


def main():
    rclpy.init()
    node = ContactMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

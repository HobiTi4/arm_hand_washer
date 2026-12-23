"""contact_monitor: contact wrench at the TCP estimated from the joint efforts. Monitor only: it commands nothing.

Subscribes /joint_states (joint1..joint7 positions + efforts), publishes geometry_msgs/WrenchStamped on
/contact_wrench_estimate (the wrench the tool applies to the glass, in the TCP frame; force.z = normal force) and
logs the mean normal force every `log_period` seconds. The arm + tool model is the generated MuJoCo model.

/contact_monitor/zero (std_srvs/Trigger): the arm has been standing for ZERO_TIME with the blade in the air, take the torques
of that time as 0 N. If they do not look like joint torques at all, nothing is published until a later zeroing succeeds.
"""
from collections import deque
import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Vector3, Wrench, WrenchStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from window_washer.contact_force import JOINTS, ArmModel, TorqueMismatch, normal_force, torque_offset
from window_washer.topics import FORCE_ZERO_SERVICE, JOINT_STATES_TOPIC, WRENCH_TOPIC

ZERO_TIME = 1.0             # [s] of joint states averaged by the zeroing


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
        self.offset = np.zeros(7)       # torque offset [N*m]; None: the efforts are no torques, publish nothing
        self.zeroed = False
        self.samples = deque()          # (time [s], q, tau) of the last ZERO_TIME
        self.pub = self.create_publisher(WrenchStamped, WRENCH_TOPIC, 10)
        self.create_subscription(JointState, JOINT_STATES_TOPIC, self.on_joint_states, 10)
        self.create_service(Trigger, FORCE_ZERO_SERVICE, self.on_zero)
        self.forces, self.last_log = [], self.get_clock().now()
        self.get_logger().info(f"model {model_path}, publishing {WRENCH_TOPIC} in {self.frame_id}")

    def recent_samples(self):
        """self.samples without those older than ZERO_TIME."""
        oldest = self.get_clock().now().nanoseconds * 1e-9 - ZERO_TIME
        while self.samples and self.samples[0][0] < oldest:
            self.samples.popleft()
        return self.samples

    def on_zero(self, _, response):
        q, tau = (np.array([s[i] for s in self.recent_samples()]) for i in (1, 2))
        try:
            offset = torque_offset(self.model, q, tau)
        except ValueError as e:
            response.success, response.message = False, f"not zeroed: {e}"
            if isinstance(e, TorqueMismatch):
                self.offset, self.zeroed = None, False
                response.message += ". No force is published until a zeroing succeeds"
            self.get_logger().error(response.message)
            return response
        force = [normal_force(self.model.wrench(qi, ti, damping=self.damping)) for qi, ti in zip(q, tau, strict=True)]
        self.offset, self.zeroed = offset, True
        response.success = True
        response.message = (f"zeroed: torque offset {offset.round(2).tolist()} N*m, was {np.mean(force):.1f} N of normal force "
                            f"(noise of one sample {np.std(force):.1f} N)")
        self.get_logger().info(response.message)
        return response

    def on_joint_states(self, msg):
        def joints(values):
            """joint1..7 of a JointState field, NaN if missing (fake hardware sends NaN efforts itself)."""
            by_name = dict(zip(msg.name, values, strict=True)) if len(values) == len(msg.name) else {}
            return np.array([by_name.get(j, np.nan) for j in JOINTS])

        q, tau, qd = joints(msg.position), joints(msg.effort), joints(msg.velocity)
        # all zero = a driver that has no torques yet (an arm that holds itself never measures seven exact zeros)
        if not np.isfinite([q, tau]).all() or not tau.any():
            self.get_logger().warn("joint_states without joint1..7 positions and efforts: no force estimate", throttle_duration_sec=5.0)
            return
        self.samples.append((self.get_clock().now().nanoseconds * 1e-9, q, tau))
        self.recent_samples()
        if self.offset is None:
            self.get_logger().warn("efforts do not fit the arm model: no force estimate, zero again", throttle_duration_sec=5.0)
            return
        w = self.model.wrench(q, tau - self.offset, qd if np.isfinite(qd).all() else None, self.damping)
        out = WrenchStamped()
        out.header.stamp, out.header.frame_id = msg.header.stamp, self.frame_id
        out.wrench = Wrench(force=Vector3(x=w[0], y=w[1], z=w[2]), torque=Vector3(x=w[3], y=w[4], z=w[5]))
        self.pub.publish(out)
        self.forces.append(normal_force(w))
        now = self.get_clock().now()
        if (now - self.last_log).nanoseconds * 1e-9 >= self.log_period:
            f = np.array(self.forces)
            self.get_logger().info(f"normal force {f.mean():.1f} N (min {f.min():.1f}, max {f.max():.1f}, n={len(f)})"
                                   + ("" if self.zeroed else ", not zeroed"))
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

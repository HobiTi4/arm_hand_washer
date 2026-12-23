"""contact_monitor: which joint states it turns into a wrench (needs rclpy: runs under colcon test)."""
import math

import rclpy
from sensor_msgs.msg import JointState

from window_washer.contact_force import JOINTS
from window_washer.contact_monitor import ContactMonitor


def test_nan_joint_states_give_no_nan_wrench():
    rclpy.init()
    try:
        node = ContactMonitor()
        got = []
        node.pub.publish = got.append
        nan = [math.nan] * 7
        zero = [0.0] * 7
        node.on_joint_states(JointState(name=JOINTS, position=zero, velocity=zero, effort=nan))      # fake hardware
        node.on_joint_states(JointState(name=JOINTS, position=nan, velocity=zero, effort=zero))
        node.on_joint_states(JointState(name=JOINTS, position=zero, velocity=zero))                  # no efforts
        assert got == []
        node.on_joint_states(JointState(name=JOINTS, position=zero, velocity=nan, effort=zero))      # as if not moving
        assert len(got) == 1 and math.isfinite(got[0].wrench.force.z)
        node.destroy_node()
    finally:
        rclpy.try_shutdown()

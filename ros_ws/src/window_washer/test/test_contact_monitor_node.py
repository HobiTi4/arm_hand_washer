"""contact_monitor: which joint states it turns into a wrench, zeroing (needs rclpy: runs under colcon test)."""
import math

import numpy as np
import pytest
import rclpy
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from window_washer import contact_monitor
from window_washer.contact_force import JOINTS

Q = np.array([-0.62, -0.63, -0.44, 1.36, 1.08, 1.35, -0.69])       # home_q of poc.yaml


@pytest.fixture
def monitor():
    """(node, list of the wrenches it published)"""
    rclpy.init()
    node, got = contact_monitor.ContactMonitor(), []
    node.pub.publish = got.append
    yield node, got
    node.destroy_node()
    rclpy.try_shutdown()


def feed(node, tau, n=30):
    for _ in range(n):
        node.on_joint_states(JointState(name=JOINTS, position=Q.tolist(), velocity=[0.0] * 7, effort=list(tau)))


def zero(node):
    return node.on_zero(Trigger.Request(), Trigger.Response())


def test_joint_states_without_efforts_give_no_wrench(monitor):
    node, got = monitor
    nan, zero, one = [math.nan] * 7, [0.0] * 7, [1.0] * 7
    node.on_joint_states(JointState(name=JOINTS, position=zero, velocity=zero, effort=nan))      # fake hardware
    node.on_joint_states(JointState(name=JOINTS, position=nan, velocity=zero, effort=one))
    node.on_joint_states(JointState(name=JOINTS, position=zero, velocity=zero))                  # no efforts
    node.on_joint_states(JointState(name=JOINTS, position=zero, velocity=zero, effort=zero))     # a driver without torques yet
    assert got == []
    node.on_joint_states(JointState(name=JOINTS, position=zero, velocity=nan, effort=one))       # as if not moving
    assert len(got) == 1 and math.isfinite(got[0].wrench.force.z)


def test_zeroing_removes_the_offset(monitor):
    node, got = monitor
    assert not zero(node).success                              # no joint states yet
    tau = node.model.evaluate(Q)[0] + [1.6, -1.6, 1.2, -1.0, 0.8, 0.5, -0.4]
    feed(node, tau)
    assert abs(got[-1].wrench.force.z) > 1.0                   # looks like a contact
    r = zero(node)
    assert r.success, r.message
    feed(node, tau, n=1)
    assert abs(got[-1].wrench.force.z) < 1e-6


def test_old_joint_states_are_not_used_for_zeroing(monitor, monkeypatch):
    node, _ = monitor
    feed(node, node.model.evaluate(Q)[0])
    monkeypatch.setattr(contact_monitor, "ZERO_TIME", -1.0)    # everything received so far is too old
    assert not zero(node).success


def test_nothing_is_published_after_efforts_that_are_no_torques(monitor):
    node, got = monitor
    tau = node.model.evaluate(Q)[0]
    feed(node, -tau)
    assert not zero(node).success
    got.clear()
    feed(node, -tau)
    assert got == []
    node.samples.clear()
    feed(node, tau)
    assert zero(node).success
    feed(node, tau, n=1)
    assert len(got) == 1

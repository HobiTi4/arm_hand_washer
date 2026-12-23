"""contact_monitor: which joint states it turns into a wrench, zeroing (needs rclpy: runs under colcon test)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from window_washer import contact_monitor
from window_washer.contact_force import JOINTS

Q = np.array([-0.62, -0.63, -0.44, 1.36, 1.08, 1.35, -0.69])       # home_q of poc.yaml
BIAS = np.array([1.6, -1.6, 1.2, -1.0, 0.8, 0.5, -0.4])            # [N*m] 2 % of the motor limits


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
    node.offset = np.zeros(7)                                  # as after a zeroing
    nan, zeros, ones = [math.nan] * 7, [0.0] * 7, [1.0] * 7
    node.on_joint_states(JointState(name=JOINTS, position=zeros, velocity=zeros, effort=nan))       # fake hardware
    node.on_joint_states(JointState(name=JOINTS, position=nan, velocity=zeros, effort=ones))
    node.on_joint_states(JointState(name=JOINTS, position=zeros, velocity=zeros))                   # no efforts
    node.on_joint_states(JointState(name=JOINTS, position=zeros, velocity=zeros, effort=zeros))     # a driver without torques yet
    assert got == []
    node.on_joint_states(JointState(name=JOINTS, position=zeros, velocity=nan, effort=ones))        # as if not moving
    assert len(got) == 1 and math.isfinite(got[0].wrench.force.z)


def test_nothing_is_published_before_a_successful_zeroing(monitor):
    node, got = monitor
    tau = node.model.evaluate(Q)[0]
    assert not zero(node).success                              # no joint states yet
    feed(node, -tau)                                           # wrong sign
    assert not zero(node).success
    feed(node, -tau)
    assert got == []
    node.samples.clear()
    feed(node, tau + BIAS)
    assert got == []
    r = zero(node)
    assert r.success, r.message
    feed(node, tau + BIAS, n=1)
    assert len(got) == 1 and abs(got[0].wrench.force.z) < 1e-6


def test_a_refused_zeroing_keeps_the_previous_zero(monitor):
    node, got = monitor
    tau, J = node.model.evaluate(Q)
    feed(node, tau + BIAS)
    assert zero(node).success
    node.samples.clear()
    pressed = tau + BIAS + J.T @ [0, 0, 20.0, 0, 0, 0]
    feed(node, pressed)
    r = zero(node)
    assert not r.success and "20.0 N" in r.message, r.message
    got.clear()
    feed(node, pressed, n=1)
    assert got[0].wrench.force.z == pytest.approx(20.0, abs=0.1)


def test_joint_states_that_get_too_old_during_the_zeroing(monitor, monkeypatch):
    """Time goes on while the service runs: q and tau must still come from the same joint states."""
    node, _ = monitor
    clock = {"t": 0.0, "step": 0.01}

    def monotonic():
        clock["t"] += clock["step"]
        return clock["t"]

    monkeypatch.setattr(contact_monitor, "time", SimpleNamespace(monotonic=monotonic))
    feed(node, node.model.evaluate(Q)[0], n=120)               # more than ZERO_TIME of joint states, 10 ms apart
    clock["step"] = 0.05
    r = zero(node)
    assert r.success, r.message
    clock["t"] += 10.0                                         # all of them are old now
    assert not zero(node).success

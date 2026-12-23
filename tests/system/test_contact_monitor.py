"""contact_monitor node: joint states of a blade pressed on the glass in MuJoCo -> the published normal force.

The joint states come on /xarm/joint_states, the topic of the driver, as on the real arm.
"""
import subprocess
import time

import numpy as np
from helpers import press, start, stop
from window_washer.contact_force import JOINTS
from window_washer.topics import FORCE_ZERO_SERVICE

BIAS = np.array([1.6, -1.6, 1.2, -1.0, 0.8, 0.5, -0.4])        # [N*m] error of the measured torques, 2 % of the motor limits


def test_contact_monitor_publishes_the_contact_force(ros):
    from geometry_msgs.msg import WrenchStamped
    from sensor_msgs.msg import JointState
    from std_srvs.srv import Trigger

    _, _, q_air, tau_air, _ = press(-0.030)                    # in front of the glass
    _, _, q, tau, f_true = press(0.009)
    assert f_true > 10.0
    proc = start(["ros2", "run", "window_washer", "contact_monitor", "--ros-args", "-p", "log_period:=0.2",
                  "-r", "/joint_states:=/xarm/joint_states"],
                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    node = ros.create_node("contact_monitor_test")
    try:
        got = []
        node.create_subscription(WrenchStamped, "/contact_wrench_estimate", got.append, 10)
        pub = node.create_publisher(JointState, "/xarm/joint_states", 10)
        # zeroing with the blade in the air: called until the node is up and has enough joint states
        js = JointState(name=JOINTS, position=q_air.tolist(), velocity=[0.0] * 7, effort=(tau_air + BIAS).tolist())
        client, answer, t0 = node.create_client(Trigger, FORCE_ZERO_SERVICE), None, time.monotonic()
        while not (answer and answer.done() and answer.result().success) and time.monotonic() < t0 + 30.0:
            js.header.stamp = node.get_clock().now().to_msg()
            pub.publish(js)
            if client.service_is_ready() and (answer is None or answer.done()):
                answer = client.call_async(Trigger.Request())
            ros.spin_once(node, timeout_sec=0.02)
        assert answer and answer.done() and answer.result().success, "not zeroed"
        got.clear()
        # then the same torque error with the blade on the glass
        js = JointState(name=JOINTS, position=q.tolist(), velocity=[0.0] * 7, effort=(tau + BIAS).tolist())
        t0, t_first = time.monotonic(), float("inf")
        # until a few wrenches came and at least one log period has passed since the first one, at most 30 s
        while (len(got) < 5 or time.monotonic() < t_first + 0.5) and time.monotonic() < t0 + 30.0 and proc.poll() is None:
            js.header.stamp = node.get_clock().now().to_msg()
            pub.publish(js)
            ros.spin_once(node, timeout_sec=0.05)
            if got and t_first == float("inf"):
                t_first = time.monotonic()
        assert got, "no wrench published"
        w = got[-1]
        assert w.header.frame_id == "link_tcp"
        assert abs(w.wrench.force.z - f_true) < 0.1 + 0.005 * f_true
    finally:
        node.destroy_node()
        stop(proc)
        log = proc.stdout.read()
    print(log)
    assert "normal force" in log

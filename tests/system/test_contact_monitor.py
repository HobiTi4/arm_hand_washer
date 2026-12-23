"""contact_monitor node: joint states of a blade pressed on the glass in MuJoCo -> the published normal force."""
import subprocess
import time

from helpers import press, start, stop
from window_washer.contact_force import JOINTS


def test_contact_monitor_publishes_the_contact_force(ros):
    from geometry_msgs.msg import WrenchStamped
    from sensor_msgs.msg import JointState

    _, _, q, tau, f_true = press(0.009)
    assert f_true > 10.0
    proc = start(["ros2", "run", "window_washer", "contact_monitor", "--ros-args", "-p", "log_period:=0.2"],
                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    node = ros.create_node("contact_monitor_test")
    try:
        got = []
        node.create_subscription(WrenchStamped, "/contact_wrench_estimate", got.append, 10)
        pub = node.create_publisher(JointState, "/joint_states", 10)
        js = JointState(name=JOINTS, position=q.tolist(), velocity=[0.0] * 7, effort=tau.tolist())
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

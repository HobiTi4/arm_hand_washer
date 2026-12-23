"""Nodes window_gate (results of perception -> one trusted /window) and window_manual (the measured window)."""
import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from helpers import start, stop
from simlib import WINDOW_SIM

POC_YAML = Path(__file__).resolve().parents[2] / "ros_ws/src/window_washer/config/poc.yaml"


class Perception:
    """A camera that moves in front of the window and reports it in its own frame, as perception will."""

    def __init__(self, rclpy):
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from tf2_ros import TransformBroadcaster
        from window_washer.topics import WINDOW_RAW_TOPIC
        from window_washer.window import Window
        from window_washer.window_gate import WindowGate
        from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg
        from window_washer_msgs.msg import Window as WindowMsg

        self.truth = Window.from_yaml(WINDOW_SIM)
        self.gate = WindowGate()
        self.node = rclpy.create_node("perception")
        self.raw = self.node.create_publisher(WindowMsg, WINDOW_RAW_TOPIC, qos_profile_sensor_data)
        self.tf = TransformBroadcaster(self.node)
        self.got = []
        self.node.create_subscription(WindowMsg, WINDOW_TOPIC, lambda m: self.got.append(from_msg(m)), WINDOW_QOS)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.gate)
        self.executor.add_node(self.node)
        self.rng = np.random.default_rng(0)
        self.k = 0
        self.spin(1.0)                                              # discovery

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.executor.spin_once(timeout_sec=0.01)

    def see(self, window, with_tf=True):
        """One result: `window` (in link_base) with noise, in the frame of the camera at this moment; its transform is
        sent after the result."""
        from geometry_msgs.msg import TransformStamped
        from window_washer.window import quat_xyzw_from_matrix
        from window_washer.window_error import axis_angle_matrix
        from window_washer.window_filter import transform_window
        from window_washer.window_msg import to_msg
        self.k += 1
        t = np.array([0.2, 0.3 * np.sin(self.k / 5), 0.5])
        R = axis_angle_matrix([0.3, 1, 0.2], 1.5 + 0.3 * np.cos(self.k / 7))
        noise = window.rotation @ self.rng.normal(0, [0.004, 0.004, 0.001])
        seen = transform_window(replace(window, position=window.position + noise), R.T, -R.T @ t, "camera")
        stamp = self.node.get_clock().now().to_msg()
        self.raw.publish(to_msg(seen, stamp))
        self.spin(0.01)
        if with_tf:
            msg = TransformStamped(child_frame_id="camera")
            msg.header.frame_id, msg.header.stamp = "link_base", stamp
            tr, q = msg.transform, quat_xyzw_from_matrix(R)
            tr.translation.x, tr.translation.y, tr.translation.z = t
            tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w = q
            self.tf.sendTransform(msg)
        self.spin(0.02)

    def close(self):
        self.gate.destroy_node()
        self.node.destroy_node()


@pytest.fixture
def perception(ros):
    p = Perception(ros)
    yield p
    p.close()


def assert_window(got, truth):
    assert got.frame_id == "link_base" and got.kind == truth.kind
    assert np.allclose(got.position, truth.position, atol=0.004)
    assert np.allclose(got.rotation, truth.rotation, atol=1e-3)
    assert (got.width, got.height) == pytest.approx((truth.width, truth.height))


def test_gate_publishes_once_until_a_new_search(perception):
    from std_srvs.srv import Trigger
    from window_washer.topics import WINDOW_SEARCH_SERVICE
    p, truth = perception, perception.truth
    upside_down = replace(truth, rotation=truth.rotation * [-1, -1, 1])
    for k in range(50):
        p.see(upside_down if k % 5 == 0 else truth)
    p.spin(0.3)
    assert len(p.got) == 1, p.gate.filter and p.gate.filter.status
    assert p.gate.rejected >= 7
    assert_window(p.got[0], truth)

    moved = replace(truth, position=truth.position + [0.05, 0.1, 0.0], kind="board")
    for _ in range(40):
        p.see(moved)
    assert len(p.got) == 1, "/window changed without a new search"

    client = p.node.create_client(Trigger, WINDOW_SEARCH_SERVICE)
    assert client.wait_for_service(5.0)
    future = client.call_async(Trigger.Request())
    p.spin(0.3)
    assert future.result().success
    assert len(p.got) == 1
    for _ in range(40):
        p.see(moved)
    p.spin(0.3)
    assert len(p.got) == 2
    assert_window(p.got[1], moved)


def test_gate_ignores_results_it_cannot_place(perception):
    """No transform at the time stamp (the latest one would put the window somewhere else), no stamp, no rotation."""
    from window_washer.window_msg import to_msg
    p = perception
    p.see(p.truth)
    for _ in range(35):
        p.see(p.truth, with_tf=False)
    unstamped = to_msg(replace(p.truth, frame_id="camera"))
    no_rotation = to_msg(p.truth)
    no_rotation.pose.orientation.w = no_rotation.pose.orientation.x = 0.0
    for msg in (unstamped, no_rotation):
        p.raw.publish(msg)
        p.spin(0.05)
    p.spin(1.0)
    assert p.got == []
    assert p.gate.rejected == 37
    assert len(p.gate.filter.results) == 1


def test_gate_does_not_compete_with_another_window_publisher(perception):
    from window_washer.window_gate import other_window_sources
    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC
    from window_washer_msgs.msg import Window as WindowMsg
    p = perception
    other = p.node.create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS)
    p.spin(0.5)
    for _ in range(40):
        p.see(p.truth)
    assert p.got == []
    p.node.destroy_publisher(other)
    p.spin(0.5)
    p.see(p.truth)
    p.spin(0.3)
    assert len(p.got) == 1
    assert other_window_sources(p.gate) == []
    p.node.create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS)     # one that appears later is noticed as well
    p.spin(0.5)
    assert other_window_sources(p.gate) == ["perception"]


def run_manual(*params):
    """Start window_manual with poc.yaml and `params`; returns the process."""
    args = [a for p in params for a in ("-p", p)]
    return start(["ros2", "run", "window_washer", "window_manual", "--ros-args", "--params-file", str(POC_YAML), *args],
                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})


MEASURED = ("manual_kind:=board", "manual_distance:=0.8", "manual_width:=1", "manual_height:=0.6",
            "manual_center_height:=0.4", "manual_offset_left:=-0.1")


def test_manual_window_is_published_latched_and_described(ros):
    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg
    from window_washer_msgs.msg import Window as WindowMsg
    proc = run_manual(*MEASURED)
    node = ros.create_node("manual_test")
    try:
        text = ""
        while "Keep this node running" not in text and proc.poll() is None:
            text += proc.stdout.readline()
        assert "top left corner:     0.800 m ahead, 0.400 m to the LEFT, 0.700 m ABOVE the base" in text
        got = []
        node.create_subscription(WindowMsg, WINDOW_TOPIC, got.append, WINDOW_QOS)
        end = time.monotonic() + 10
        while not got and time.monotonic() < end:
            ros.spin_once(node, timeout_sec=0.1)
        w = from_msg(got[0])
        assert (w.kind, w.width, w.height) == ("board", 1.0, 0.6)
        assert np.allclose(w.position, [0.8, -0.1, 0.4]) and np.allclose(w.normal, [-1, 0, 0])

        second = run_manual(*MEASURED)                              # two latched windows would be ambiguous
        out, _ = second.communicate(timeout=30)
        assert second.returncode != 0 and "already publishes /window" in out
    finally:
        node.destroy_node()
        stop(proc)


@pytest.mark.parametrize("params, reason", [
    ((), "manual_kind (window or board), manual_distance, manual_width, manual_height, manual_center_height"),
    ((*MEASURED, "manual_distance:=80"), "distance 80.000 m is outside"),              # centimetres
    ((*MEASURED, "manual_kind:=whiteboard"), "unknown kind 'whiteboard'"),
])
def test_manual_refuses_missing_or_wrong_numbers(ros, params, reason):
    out, _ = (proc := run_manual(*params)).communicate(timeout=30)
    assert proc.returncode != 0
    assert "NOTHING published" in out and reason in out

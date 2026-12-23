"""Node window_source: publishes the scene's ground-truth window on /window, latched, with an optional known error."""
import os
import select
import subprocess
import sys
import time

import numpy as np
import pytest
from helpers import start, stop
from simlib import WINDOW_SIM


def receive_window(rclpy, params, timeout=20.0):
    """Start window_source with `params`, wait until it published, then subscribe and return the received message."""
    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC
    from window_washer_msgs.msg import Window as WindowMsg

    args = [a for name, value in params.items() for a in ("-p", f"{name}:={value}")]
    proc = start(["ros2", "run", "window_washer", "window_source", "--ros-args", *args],
                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                 env={**os.environ, "PYTHONUNBUFFERED": "1", "RCUTILS_LOGGING_BUFFERED_STREAM": "0"})
    node = rclpy.create_node("window_source_test")
    try:
        # subscribe only after the node logged that it published: the message must come from the latched history
        deadline = time.monotonic() + timeout
        line = ""
        while "Published" not in line and proc.poll() is None and time.monotonic() < deadline:
            if select.select([proc.stdout], [], [], 0.1)[0]:
                line = proc.stdout.readline()
                sys.stdout.write(line)
        assert "Published" in line, "window_source did not publish"
        assert proc.poll() is None, "window_source exited"
        got = []
        node.create_subscription(WindowMsg, WINDOW_TOPIC, got.append, WINDOW_QOS)
        while not got and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        assert got, "no window received"
        return got[0]
    finally:
        node.destroy_node()
        stop(proc)


def test_publishes_ground_truth_latched(ros):
    from window_washer.window import Window
    from window_washer.window_msg import from_msg
    truth = Window.from_yaml(WINDOW_SIM)
    win = from_msg(receive_window(ros, {}))
    assert win.frame_id == truth.frame_id
    assert np.allclose(win.position, truth.position, atol=1e-9)
    assert np.allclose(win.rotation, truth.rotation, atol=1e-9)
    assert (win.width, win.height) == pytest.approx((truth.width, truth.height))


def test_publishes_with_error(ros, tmp_path):
    from window_washer.window import Window
    from window_washer.window_error import apply_error
    from window_washer.window_msg import from_msg
    window_file = tmp_path / "window.yaml"            # another frame_id than the default: a lost one shows
    window_file.write_text(WINDOW_SIM.read_text().replace("link_base", "camera_link"))
    truth = Window.from_yaml(window_file)
    error = dict(normal_offset=0.03, offset_x=-0.01, offset_y=0.02, tilt_deg=5.0, tilt_axis_deg=30.0)
    win = from_msg(receive_window(ros, {"window_file": str(window_file), **error}))
    expected = apply_error(truth, **error)
    assert win.frame_id == "camera_link"
    assert np.allclose(win.position, expected.position, atol=1e-9)
    assert np.allclose(win.rotation, expected.rotation, atol=1e-9)
    assert np.allclose(truth.rotation.T @ (win.position - truth.position), [-0.01, 0.02, 0.03])
    assert np.degrees(np.arccos(win.normal @ truth.normal)) == pytest.approx(5.0, abs=1e-6)
    assert (win.width, win.height) == pytest.approx((truth.width, truth.height))

"""sim_camera + perception + window_gate: the arm goes through the view poses, /window_raw and /window are the window of the scene. The clock of the joint
states jumps by 3.2 s on the way, as the clock of a WSL machine does."""
import os
import subprocess
import time

import numpy as np
import pytest
import yaml
from conftest import ROOT
from helpers import start, stop
from perception_error import compare
from simlib import CONFIG, WINDOW_SIM

POC_FILE = ROOT / "ros_ws/src/window_washer/config/poc.yaml"
POC = yaml.safe_load(POC_FILE.read_text())["/**"]["ros__parameters"]


@pytest.mark.timing       # a machine that stands still leaves gaps in the joint states: pictures are ignored for that reason then
def test_window_raw_from_the_view_poses(ros, out_dir):
    from rclpy.time import Time
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from window_washer.contact_force import JOINTS
    from window_washer.image_msg import from_msg as image_from_msg
    from window_washer.topics import PERCEPTION_IMAGE_TOPIC, PERCEPTION_RESET_SERVICE, PERCEPTION_STATUS_TOPIC, WINDOW_RAW_TOPIC
    from window_washer.window import Window
    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg
    from window_washer_msgs.msg import Window as WindowMsg

    log = open(out_dir / "perception.log", "w+")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "RCUTILS_LOGGING_BUFFERED_STREAM": "0"}
    env.pop("MUJOCO_GL", None)                                  # set by this process, but not in a shell or a launch file
    env.pop("DISPLAY", None)
    params = ["--ros-args", "--params-file", str(POC_FILE), "-p", "segmentation:=oracle"]
    tool = yaml.safe_load((CONFIG / "tool.yaml").read_text())   # the camera mount, published as launch/tool.py does it
    mount = [a for flag, x in zip(("x", "y", "z", "roll", "pitch", "yaw"), tool["camera_xyz"] + tool["camera_rpy"], strict=True)
             for a in (f"--{flag}", str(x))]
    procs = [start(cmd, stdout=log, stderr=subprocess.STDOUT, env=env) for cmd in (
        ["ros2", "run", "tf2_ros", "static_transform_publisher", *mount, "--frame-id", tool["camera_parent"], "--child-frame-id", "camera_link"],
        ["ros2", "run", "window_washer", "sim_camera"], ["ros2", "run", "window_washer", "perception", *params],
        ["ros2", "run", "window_washer", "window_gate", "--ros-args", "--params-file", str(POC_FILE)])]
    node = ros.create_node("perception_test")
    joints = node.create_publisher(JointState, "/joint_states", 10)
    got, final = [], []
    node.create_subscription(WindowMsg, WINDOW_RAW_TOPIC, got.append, 10)
    node.create_subscription(WindowMsg, WINDOW_TOPIC, final.append, WINDOW_QOS)
    status = []
    node.create_subscription(String, PERCEPTION_STATUS_TOPIC, lambda msg: status.append(msg.data), WINDOW_QOS)
    outlines = []                                               # red pixels of the live pictures: only a surface found has an outline
    node.create_subscription(Image, PERCEPTION_IMAGE_TOPIC,
                             lambda msg: outlines.append(int((image_from_msg(msg)[20:] == (255, 40, 40)).all(-1).sum())), 1)
    reset = node.create_client(Trigger, PERCEPTION_RESET_SERVICE)
    jump = 0.0                                                  # [s] of the clock

    def drive(path, seconds, until=lambda: False):
        """Publish joint states along path(s), s = 0..1, for `seconds` or until the condition holds."""
        begin = time.monotonic()
        while (s := (time.monotonic() - begin) / seconds) < 1 and not until():
            stamp = Time(nanoseconds=int((time.time() + jump) * 1e9)).to_msg()
            msg = JointState(name=JOINTS, position=[float(x) for x in path(s)])
            msg.header.stamp = stamp
            joints.publish(msg)
            ros.spin_once(node, timeout_sec=0.01)
            time.sleep(0.01)

    def text():
        log.flush()
        return (out_dir / "perception.log").read_text()

    poses = np.reshape(POC["view_poses"], (-1, 7))
    try:
        drive(lambda s: poses[0], 60, until=lambda: status and status[-1].endswith("not seen yet"))
        assert status[-1] == "right, bottom edge of the window not seen yet", text()
        drive(lambda s: poses[0], 10, until=lambda: outlines)
        assert outlines and not any(outlines)
        for i, (a, b) in enumerate(zip(poses[:-1], poses[1:], strict=True)):
            jump = 3.2 if i % 2 == 0 else 0.0                   # forwards and backwards
            drive(lambda s, a=a, b=b: a + s * (b - a), 1.5)
            drive(lambda s, b=b: b, 30, until=lambda i=i: f" {i + 2} views" in text())
        drive(lambda s: poses[-1], 60, until=lambda: final)     # the gate needs 30 results
        assert len(final) == 1, text()
        drive(lambda s: poses[-1], 10, until=lambda: outlines[-1])
        assert outlines[-1] > 100
        true = Window.from_yaml(WINDOW_SIM)
        for msg in [*final, *got]:                              # also those before the last pose
            normal, along, angle, width, height = compare(from_msg(msg), true)
            assert normal < 1.0 and along < 1.5 and angle < 0.1 and max(abs(width), abs(height)) < 3.0

        # pictures of a moving arm do not count
        slow = lambda s: poses[-1] + 0.3 * s
        drive(slow, 3.0)                                        # pictures from before the motion are still being looked at
        got.clear()
        outlines.clear()
        drive(lambda s: slow(1 + 2 * s), 3.0)
        assert outlines and not any(outlines)                   # still live, but not evaluated
        assert not got and "picture ignored: the arm moves" in text()
        assert status[-1].startswith("window: width 0.")               # still what was found, for whoever reads it after the motion

        assert reset.wait_for_service(timeout_sec=5)
        future = reset.call_async(Trigger.Request())
        drive(lambda s: poses[0], 20, until=lambda: future.done() and status[-1].endswith("edge of the window not seen yet"))
        assert future.done() and future.result().success and not got, status[-1]        # one view is not enough again
    finally:
        node.destroy_node()
        for p in procs:
            stop(p)
        log.close()

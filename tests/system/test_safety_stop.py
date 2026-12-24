"""safety_monitor stops the arm on its own: the real joint_trajectory_controller on fake hardware, a motion somebody
started, and neither an executor nor a living scenario (the state stays TRANSFER)."""
import subprocess
import time
from dataclasses import replace

import numpy as np
import pytest
from example_lanes import WINDOW
from helpers import start, stop
from test_safety_monitor import NODE, POC
from window_washer.contact_force import JOINTS
from window_washer.topics import JOINT_STATES_TOPIC, STATE_TOPIC, STOP_TOPIC, TRAJECTORY_ACTION


@pytest.fixture
def running(ros, out_dir):
    with open(out_dir / "safety_stop.log", "w") as log:
        out = dict(stdout=log, stderr=subprocess.STDOUT)
        procs = [start(["ros2", "launch", "window_washer_description", "fake_moveit.launch.py", "show_rviz:=false"], **out),
                 start(NODE + ["--ros-args", "--params-file", str(POC)], **out)]
        try:
            yield
        finally:
            for p in reversed(procs):
                stop(p)


def test_stops_cancel_the_motion_without_an_executor(ros, running):
    from action_msgs.msg import GoalStatus
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionClient
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectoryPoint
    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg

    node, track, stops = ros.create_node("safety_stop_test"), [], []

    def on_joints(msg):
        if set(JOINTS) <= set(msg.name):
            track.append((time.monotonic(), [msg.position[msg.name.index(j)] for j in JOINTS]))

    node.create_subscription(JointState, JOINT_STATES_TOPIC, on_joints, 10)
    node.create_subscription(String, STOP_TOPIC, lambda msg: stops.append(msg.data), 10)
    stop_pub = node.create_publisher(String, STOP_TOPIC, 10)
    states = node.create_publisher(String, STATE_TOPIC, WINDOW_QOS)
    windows = node.create_publisher(type(to_msg(WINDOW)), WINDOW_TOPIC, WINDOW_QOS)
    client = ActionClient(node, FollowJointTrajectory, TRAJECTORY_ACTION)

    def spin(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            ros.spin_once(node, timeout_sec=0.02)

    def turn(seconds):
        """Starts turning joint 7 by 1 rad in 10 s (TCP at 5 mm/s) and goes on for `seconds` -> future of the result."""
        goal = FollowJointTrajectory.Goal()
        target = np.array(track[-1][1]) + np.eye(7)[6]
        goal.trajectory.joint_names = JOINTS
        goal.trajectory.points = [JointTrajectoryPoint(positions=target.tolist(), time_from_start=Duration(sec=10))]
        sent = client.send_goal_async(goal)
        ros.spin_until_future_complete(node, sent, timeout_sec=5.0)
        assert sent.result().accepted
        result = sent.result().get_result_async()
        spin(seconds)
        return result

    def moved_since(t):
        q = np.array([q for s, q in track if s >= t])
        return np.abs(q - q[0]).max()

    def time_to_stop(t0):
        """Seconds from t0 to the last change of the joints; they must stand still for at least 0.5 s after it."""
        spin(1.0)
        q, t = np.array([q for _, q in track]), np.array([s for s, _ in track])
        last = t[1:][np.abs(np.diff(q, axis=0)).max(axis=1) > 1e-6][-1]
        assert t[-1] - last > 0.5, "the arm still moves"
        return last - t0

    try:
        end = time.monotonic() + 60.0
        while not (track and client.server_is_ready() and node.count_publishers(STOP_TOPIC) == 2):
            assert time.monotonic() < end, "fake hardware or safety_monitor did not start"
            spin(0.1)
        windows.publish(to_msg(WINDOW))
        spin(2.0)                                              # safety_monitor finds the controller

        states.publish(String(data="TRANSFER"))
        result = turn(1.5)
        assert not stops and moved_since(track[-1][0] - 1.0) > 0.05, "the motion must run undisturbed first"

        t0 = time.monotonic()                                  # 1. one message from somebody else
        stop_pub.publish(String(data="operator"))
        took = {"stop of another node": time_to_stop(t0)}
        assert result.done() and result.result().status == GoalStatus.STATUS_CANCELED

        result = turn(1.0)                                     # 2. an alarm of its own
        assert set(stops) == {"operator"} and not result.done()
        t0 = time.monotonic()
        windows.publish(to_msg(replace(WINDOW, position=WINDOW.position - [0.05, 0, 0])))
        took["own alarm"] = time_to_stop(t0)
        assert result.done() and result.result().status == GoalStatus.STATUS_CANCELED
        assert "a corner moved by 50 mm" in stops[-1]

        t0 = time.monotonic()                                  # 3. somebody goes on although the alarm stands
        result = turn(0.5)
        assert result.done() and result.result().status == GoalStatus.STATUS_CANCELED and moved_since(t0) < 0.03

        states.publish(String(data="STOPPED: window"))         # 4. acknowledged: motions are possible again
        windows.publish(to_msg(WINDOW))
        spin(0.3)
        states.publish(String(data="TRANSFER"))
        result = turn(1.0)
        assert not result.done() and moved_since(track[-1][0] - 0.5) > 0.02

        stops.clear()                                          # 5. the scenario died and is started again: IDLE, but the
        t0 = time.monotonic()                                  #    controller still runs the old motion
        states.publish(String(data="IDLE"))
        took["restarted scenario"] = time_to_stop(t0)
        assert result.done() and result.result().status == GoalStatus.STATUS_CANCELED and stops == []
        print("arm at rest after [s]:", {k: round(v, 3) for k, v in took.items()})
        assert max(took.values()) < 0.3
    finally:
        node.destroy_node()

"""The mujoco_arm node: the trajectory action, /joint_states with effort and the contact force, alone and behind MoveIt."""
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from helpers import start, stop
from plane_error import ROS_PKG, lane
from window_washer.contact_force import JOINTS
from window_washer.topics import FORCE_TRUE_TOPIC, FORCE_ZERO_SERVICE, JOINT_STATES_TOPIC, TRAJECTORY_ACTION, WRENCH_TOPIC


@pytest.fixture
def client(ros):
    """A node with what the arm published so far (states: (t, q, qd, effort, time stamp), force: (t, N), estimate: (t, N)) and
    the trajectory action."""
    from control_msgs.action import FollowJointTrajectory
    from geometry_msgs.msg import WrenchStamped
    from rclpy.action import ActionClient
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64

    node = ros.create_node("mujoco_arm_test")
    c = SimpleNamespace(node=node, states=[], force=[], estimate=[])
    c.action = ActionClient(node, FollowJointTrajectory, TRAJECTORY_ACTION)

    def on_state(msg):
        assert list(msg.name) == JOINTS
        c.states.append((time.monotonic(), np.array(msg.position), np.array(msg.velocity), np.array(msg.effort),
                         msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec))
    node.create_subscription(JointState, JOINT_STATES_TOPIC, on_state, 100)
    node.create_subscription(Float64, FORCE_TRUE_TOPIC, lambda m: c.force.append((time.monotonic(), m.data)), 100)
    node.create_subscription(WrenchStamped, WRENCH_TOPIC,
                             lambda m: c.estimate.append((time.monotonic(), m.wrench.force.z)), 100)

    def wait(done, timeout):
        """Spin until done() or for `timeout` seconds; returns done()."""
        end = time.monotonic() + timeout
        while not done() and time.monotonic() < end:
            ros.spin_once(node, timeout_sec=0.05)
        return done()

    def send(t, q, qd=None, names=JOINTS):
        """Send a trajectory; returns the goal handle once it is accepted or rejected."""
        future = c.action.send_goal_async(FollowJointTrajectory.Goal(trajectory=trajectory(t, q, qd, names)))
        assert wait(future.done, 10.0), "no answer from the action server"
        return future.result()

    def result(handle, timeout):
        future = handle.get_result_async()
        assert wait(future.done, timeout), "no result"
        return future.result()
    c.wait, c.send, c.result = wait, send, result
    yield c
    node.destroy_node()


def trajectory(t, q, qd=None, names=JOINTS):
    from builtin_interfaces.msg import Duration
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    points = [JointTrajectoryPoint(positions=np.asarray(qi, float).tolist(), velocities=[] if qd is None else qd[i].tolist(),
                                   time_from_start=Duration(sec=int(ti), nanosec=int(round(ti % 1 * 1e9))))
              for i, (ti, qi) in enumerate(zip(t, q, strict=True))]
    return JointTrajectory(joint_names=list(names), points=points)


def logged(name, out_dir, commands):
    """Start commands with their output in out_dir/name; returns the processes."""
    with open(out_dir / name, "w") as log:
        return [start(cmd, stdout=log, stderr=subprocess.STDOUT) for cmd in commands]


def test_lane_cancel_and_rejection(client, out_dir):
    """The node alone: bad goals are rejected, a lane presses the blade with ~20 N, a cancelled lane stops at once."""
    from action_msgs.msg import GoalStatus
    from action_msgs.srv import CancelGoal
    from std_srvs.srv import Trigger
    c, (t, q, qd, on) = client, lane(v_top=0.48, v_bottom=0.36)
    cancel_all = c.node.create_client(CancelGoal, TRAJECTORY_ACTION + "/_action/cancel_goal")
    zero, answers = c.node.create_client(Trigger, FORCE_ZERO_SERVICE), []

    def zeroed():
        """Ask contact_monitor for its zero (it publishes nothing without one) until it has joint states enough for it."""
        if zero.service_is_ready() and (not answers or answers[-1].done()):
            if answers and answers[-1].result().success:
                return True
            answers.append(zero.call_async(Trigger.Request()))
        return False
    procs = logged("mujoco_arm.log", out_dir, [
        ["ros2", "run", "window_washer", "mujoco_arm", "--ros-args", "-p", f"home_q:={q[0].tolist()}"],
        ["ros2", "run", "window_washer", "contact_monitor"]])
    try:
        assert c.wait(lambda: c.states and c.action.server_is_ready() and zeroed() and c.estimate, 30.0)
        before = float(re.search(r"force was (\S+) N", answers[-1].result().message)[1])
        assert abs(before) < 1.0, "the efforts look like contact while the arm stands in the air"
        for bad in (dict(t=t, q=q, names=[*JOINTS[:6], "gripper"]), dict(t=[1.0, 1.0], q=q[:2]), dict(t=[], q=[]),
                    dict(t=[1.0], q=[q[0][:6]]), dict(t=[1.0], q=[q[0] * np.nan]), dict(t=[1.0], q=q[:1], qd=np.full((1, 7), 0.1))):
            assert not c.send(**bad).accepted, bad

        t0 = time.monotonic()
        res = c.result(c.send(t, q, qd), t[-1] + 10.0)
        assert res.status == GoalStatus.STATUS_SUCCEEDED and res.result.error_code == 0
        assert t[-1] - 0.1 < time.monotonic() - t0 < 1.5 * t[-1], "not in real time"
        assert np.allclose(c.states[-1][1], q[-1], atol=2e-3)
        during = lambda rows: np.array([v for ti, v in rows if t0 + t[on][0] + 0.1 < ti < t0 + t[on][-1]])
        force, estimate = during(c.force), during(c.estimate)
        rate = len([s for s in c.states if s[0] > t0]) / (time.monotonic() - t0)
        print(f"wiping: true {force.mean():.1f} N [{force.min():.1f}, {force.max():.1f}], contact_monitor {estimate.mean():.1f} N,"
              f" /joint_states {rate:.0f} Hz")
        assert 17.0 < force.min() and force.max() < 23.0
        # the estimate is along TCP z, 10 deg off the glass normal: with a part of the friction, ~1 N more
        assert np.abs(estimate - force.mean()).max() < 2.5
        assert 25 < rate < 110                                  # 100 Hz; less on an overloaded machine

        # back to the start and down again, cancelled while wiping as safety_monitor does it: all goals (no id, no time)
        assert c.result(c.send([2.0, 4.0], [q[0], q[0]]), 15.0).status == GoalStatus.STATUS_SUCCEEDED
        handle = c.send(t, q, qd)
        c.wait(lambda: False, 3.5)
        assert np.abs(c.states[-1][2]).max() > 0.02, "the arm should be moving"
        t0, cancel = time.monotonic(), cancel_all.call_async(CancelGoal.Request())
        res = c.result(handle, 5.0)
        assert cancel.result().goals_canceling and res.status == GoalStatus.STATUS_CANCELED
        c.wait(lambda: False, 1.0)
        still = next(s for s in c.states if s[0] > t0 and np.abs(s[2]).max() < 1e-2)
        print(f"cancel: still after {still[0] - t0:.2f} s, moved {np.abs(c.states[-1][1] - still[1]).max():.1e} rad since")
        assert still[0] - t0 < 0.5
        assert np.abs(c.states[-1][1] - still[1]).max() < 2e-3
        assert c.force[-1][1] > 10.0                            # it holds where it was, on the glass
    finally:
        for p in procs:
            stop(p)
    assert "COLLISION" not in (out_dir / "mujoco_arm.log").read_text()


def test_the_physics_does_not_depend_on_the_wall_clock(client, out_dir):
    """With use_sim_time and no /clock the node's clock stands still, the extreme case of a wall clock that steps."""
    c = client
    procs = logged("mujoco_arm_clock.log", out_dir, [
        ["ros2", "run", "window_washer", "mujoco_arm", "--ros-args", "--params-file", str(ROS_PKG / "config" / "poc.yaml"),
         "-p", "use_sim_time:=true"]])
    try:
        assert c.wait(lambda: len(c.states) > 50, 20.0), f"{len(c.states)} joint states"
    finally:
        for p in procs:
            stop(p)


def test_on_a_busy_computer_the_arm_does_not_seem_to_jump(client, out_dir):
    """Every second computation takes 80 ms. safety_monitor stopped runs because of the speed it saw then."""
    c, slow = client, ("import itertools, time; from window_washer import mujoco_arm as m; run, turn = m.ArmSim.run, itertools.cycle([0, 0.08]); "
                       "m.ArmSim.run = lambda sim, n: (time.sleep(next(turn)), run(sim, n))[1]; m.main()")
    procs = logged("mujoco_arm_busy.log", out_dir, [[sys.executable, "-c", slow, "--ros-args", "--params-file", str(ROS_PKG / "config" / "poc.yaml")]])
    try:
        assert c.wait(lambda: c.states and c.action.server_is_ready(), 30.0)
        q0, speed = c.states[-1][1], 0.1                        # [rad/s] of joint 7
        c.send([0.5, 4.5], [q0, q0 + 4 * speed * np.eye(7)[6]])
        c.wait(lambda: c.states[-1][1][6] > q0[6] + 3 * speed, 20.0)
    finally:
        for p in procs:
            stop(p)
    q7, stamp = np.array([(s[1][6], s[4]) for s in c.states]).T
    seen = (np.diff(q7) / np.diff(stamp))[(q7[1:] > q0[6] + 0.5 * speed) & (q7[1:] < q0[6] + 3 * speed)]
    assert len(seen) > 20
    assert np.quantile(seen, 0.9) < 1.1 * speed                 # 0.9: the wall clock of WSL steps now and then


def test_the_arm_goes_on_while_python_is_busy(client, out_dir):
    """Threads that compute all the time, as one does for a moment when a long lane arrives. The physics fell behind then, until
    safety_monitor stopped the run because it heard nothing for 0.3 s. Three threads: with one it is a matter of luck."""
    c, busy = client, """
import threading
from window_washer import mujoco_arm

def compute():
    while True:
        sum(range(1000))

for _ in range(3):
    threading.Thread(target=compute, daemon=True).start()
mujoco_arm.main()
"""
    procs = logged("mujoco_arm_python.log", out_dir, [[sys.executable, "-c", busy, "--ros-args", "--params-file", str(ROS_PKG / "config" / "poc.yaml")]])
    try:
        assert c.wait(lambda: len(c.states) > 5, 60.0)
        c.states.clear()
        c.wait(lambda: False, 4.0)
    finally:
        for p in procs:
            stop(p)
    gaps = np.diff([s[0] for s in c.states])
    print(f"{len(gaps)} joint states, gaps: median {1e3 * np.median(gaps):.0f} ms, 95 % {1e3 * np.quantile(gaps, 0.95):.0f} ms")
    assert np.quantile(gaps, 0.95) < 0.1                        # 0.95: the computer itself may stand still for a moment


def test_moveit_drives_the_simulated_arm(client, out_dir):
    """mujoco_moveit.launch.py: MoveIt plans a motion off the glass from the arm's home pose and executes it."""
    from moveit_msgs.action import MoveGroup
    from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
    from rclpy.action import ActionClient
    c = client
    home_q = np.array(yaml.safe_load((ROS_PKG / "config" / "poc.yaml").read_text())["/**"]["ros__parameters"]["home_q"])
    goal_q = home_q + [0.3, -0.2, 0.2, 0.2, 0.3, -0.2, 0.5]     # free space all the way
    procs = logged("mujoco_moveit.log", out_dir, [
        ["ros2", "launch", "window_washer_description", "mujoco_moveit.launch.py", "show_rviz:=false"],
        ["ros2", "run", "window_washer", "scene_objects"], ["ros2", "run", "window_washer", "window_source"]])
    try:
        move_group = ActionClient(c.node, MoveGroup, "/move_action")
        assert c.wait(lambda: c.states and move_group.server_is_ready(), 120.0), "the launch did not come up"
        assert np.allclose(c.states[-1][1], home_q, atol=2e-3)
        c.wait(lambda: False, 3.0)                              # the planning scene gets the window
        goal = MoveGroup.Goal()
        goal.request.group_name = "xarm7"
        goal.request.allowed_planning_time = 10.0
        goal.request.num_planning_attempts = 5
        goal.request.max_velocity_scaling_factor = goal.request.max_acceleration_scaling_factor = 0.3
        goal.request.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=j, position=float(x), tolerance_above=1e-3, tolerance_below=1e-3, weight=1.0)
            for j, x in zip(JOINTS, goal_q, strict=True)])]
        future = move_group.send_goal_async(goal)
        assert c.wait(future.done, 20.0) and future.result().accepted
        res = c.result(future.result(), 60.0).result
        assert res.error_code.val == MoveItErrorCodes.SUCCESS, res.error_code
        c.wait(lambda: False, 0.5)
        assert np.allclose(c.states[-1][1], goal_q, atol=5e-3)
        assert "controller_manager" not in c.node.get_node_names(), "ros2_control is running too"
    finally:
        for p in procs:
            stop(p)
    assert "COLLISION" not in (out_dir / "mujoco_moveit.log").read_text()

"""ArmExecutor.run_lane against a controller that misbehaves: every failure must end the lane, cancel the goal and block
further motion. The real controller and MoveIt are in tests/system/test_executor.py."""
import ctypes
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from window_washer.contact_force import JOINTS
from window_washer.executor import ArmError, ArmExecutor
from window_washer.stall_guard import goal_tolerances
from window_washer.topics import JOINT_STATES_TOPIC, TRAJECTORY_ACTION

POC = Path(__file__).resolve().parents[1] / "config" / "poc.yaml"
LANE = SimpleNamespace(u=0.0, t=np.linspace(0, 0.4, 5), q=np.linspace(np.zeros(7), np.full(7, 0.02), 5))


class FakeController:
    """Trajectory action + joint states of an arm that stands at 0. `ends`: the goal's final state, None = never ends."""
    accepts, accept_delay, accepts_cancel, publishes, ends, error, closing = True, 0.0, True, True, "succeed", 0, False
    active = True

    def __init__(self, node):
        self.goals, self.cancelled, self.trajectory = 0, 0, None
        group = ReentrantCallbackGroup()
        self.pub = node.create_publisher(JointState, JOINT_STATES_TOPIC, 10)
        self.state_pub = node.create_publisher(JointTrajectoryControllerState, "/xarm7_traj_controller/controller_state", 10)
        # steady clock: a step of the wall clock (WSL) would stop the joint states for as long
        node.create_timer(0.01, self.publish, callback_group=group, clock=Clock(clock_type=ClockType.STEADY_TIME))
        ActionServer(node, FollowJointTrajectory, TRAJECTORY_ACTION, self.execute, callback_group=group,
                     goal_callback=self.on_goal, cancel_callback=self.on_cancel)

    def publish(self):
        if self.active:
            self.state_pub.publish(JointTrajectoryControllerState(joint_names=JOINTS))
        if self.publishes:
            self.pub.publish(JointState(name=JOINTS, position=[0.0] * 7))

    def on_goal(self, goal):
        time.sleep(self.accept_delay)
        self.goals, self.goal, self.trajectory = self.goals + 1, goal, goal.trajectory
        return GoalResponse.ACCEPT if self.accepts else GoalResponse.REJECT

    def on_cancel(self, _):
        return CancelResponse.ACCEPT if self.accepts_cancel else CancelResponse.REJECT

    def execute(self, goal):
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.4 or not (self.ends or self.closing):
            if goal.is_cancel_requested:
                self.cancelled += 1
                goal.canceled()
                return FollowJointTrajectory.Result()
            time.sleep(0.01)
        getattr(goal, self.ends or "abort")()
        return FollowJointTrajectory.Result(error_code=self.error, error_string="tolerance")


@pytest.fixture
def rig():
    rclpy.init()
    node = rclpy.create_node("test_executor", cli_args=["--ros-args", "--params-file", str(POC)])
    controller, arm = FakeController(node), ArmExecutor(node)
    executor = MultiThreadedExecutor(8)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not (arm._action.server_is_ready() and arm._cancel.service_is_ready() and arm._joints[1] is not None
               and arm._controller_seen > 0):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    yield controller, arm
    controller.closing = True
    executor.shutdown()
    rclpy.shutdown()
    thread.join()


def fails(arm, reason, lane=LANE):
    """run_lane raises ArmError with `reason`, and the next motion is refused because of it. Returns the duration."""
    t0 = time.monotonic()
    with pytest.raises(ArmError, match=reason):
        arm.run_lane(lane)
    took = time.monotonic() - t0
    with pytest.raises(ArmError, match=f"refused: stopped .*{reason}"):
        arm.run_lane(lane)
    return took


def test_a_good_lane_runs_and_leaves_the_arm_ready(rig):
    controller, arm = rig
    arm.run_lane(LANE)
    arm.run_lane(LANE)
    assert (controller.goals, controller.cancelled) == (2, 0)
    points = controller.trajectory.points                  # the lane's points and times, plus the velocities
    assert np.allclose([p.positions for p in points], LANE.q)
    assert np.allclose([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in points], LANE.t)
    assert np.allclose([p.velocities for p in points], np.outer([0, 0.05, 0.05, 0.05, 0], np.ones(7)))
    # after a freeze of the computer the controller must abort, not jump; start "now", whatever the wall clock says
    tolerances = goal_tolerances(LANE.t, LANE.q, 0.15)                 # max_lag of poc.yaml
    assert all(getattr(controller.goal, name) == value for name, value in tolerances.items()) and len(tolerances) == 3
    assert controller.trajectory.header.stamp.sec == 0


def test_rejected_goal(rig):
    controller, arm = rig
    controller.accepts = False
    fails(arm, "rejected by the controller")
    controller.accepts = True
    arm.reset()                                            # the operator's decision: motions are allowed again
    arm.run_lane(LANE)


@pytest.mark.parametrize("error, reason", [(FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED, "computer froze .*tolerance"),
                                           (FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED, "computer froze .*tolerance"),
                                           (FollowJointTrajectory.Result.INVALID_GOAL, "ended by the controller .*tolerance")])
def test_goal_aborted_by_the_controller(rig, error, reason):
    controller, arm = rig
    controller.ends, controller.error = "abort", error
    fails(arm, reason)


def test_controller_that_is_not_active(rig):
    controller, arm = rig
    controller.active = False
    time.sleep(1.2)
    fails(arm, "controller is not active")
    assert controller.goals == 0


def test_goal_that_never_ends(rig):
    controller, arm = rig
    controller.ends = None
    assert 3.0 < fails(arm, "not finished") < 10.0         # 0.4 s lane + 3 s, and a slow CI machine
    assert controller.cancelled == 1


def test_joint_states_stop_during_a_lane(rig):
    controller, arm = rig
    controller.ends = None
    threading.Timer(0.3, setattr, (controller, "publishes", False)).start()
    assert 0.5 < fails(arm, "no joint states") < 2.5       # silent from 0.3 s on, noticed 0.3 s later (CI: slower)
    assert controller.cancelled == 1


def test_a_stall_of_this_process_is_no_silence_of_the_arm(rig):
    controller, arm = rig
    freeze = ctypes.PyDLL(None).usleep                     # PyDLL keeps the GIL: every Python thread stands still
    for _ in range(5):
        threading.Timer(0.1, freeze, (400_000,)).start()
        arm.run_lane(LANE)


def test_stop_that_overtakes_the_goal(rig):
    controller, arm = rig
    controller.ends, controller.accept_delay = None, 0.5
    threading.Timer(0.2, arm.stop, ("operator",)).start()  # the controller has not accepted the goal yet
    assert fails(arm, "operator") < 1.5
    assert controller.cancelled == 1


def test_controller_that_ignores_the_stop(rig):
    controller, arm = rig
    controller.ends, controller.accepts_cancel = None, False
    threading.Timer(0.2, arm.stop, ("operator",)).start()
    with pytest.raises(ArmError, match="emergency stop"):
        arm.run_lane(LANE)


def test_arm_not_at_the_start_of_the_lane(rig):
    controller, arm = rig
    fails(arm, "0.050 rad away", SimpleNamespace(u=0.0, t=LANE.t, q=LANE.q + 0.05))
    assert controller.goals == 0


def test_a_second_motion_is_refused_and_does_not_disturb_the_first(rig):
    controller, arm = rig
    errors = []

    def second():
        try:
            arm.run_lane(LANE)
        except ArmError as e:
            errors.append(str(e))
    threading.Timer(0.2, second).start()
    arm.run_lane(LANE)
    assert errors == ["refused: another motion is running"] and controller.cancelled == 0


def test_stop_while_moveit_plans_a_transfer(rig, monkeypatch):
    controller, arm = rig

    def plan(*_):
        arm.stop("operator")
        return JointTrajectory(joint_names=JOINTS, points=[JointTrajectoryPoint(positions=[0.0] * 7)])
    for name, result in (("_check_scene", None), ("_problems", ""), ("is_valid", True)):
        monkeypatch.setattr(arm, name, lambda *_, result=result: result)
    monkeypatch.setattr(arm, "_plan_transfer", plan)
    with pytest.raises(ArmError, match="operator"):
        arm.move_to(np.full(7, 0.1))
    time.sleep(0.2)
    assert controller.goals == 0


def test_no_transfer_without_a_window(rig):
    controller, arm = rig
    with pytest.raises(ArmError, match="no window"):
        arm.move_to(np.zeros(7))
    assert controller.goals == 0

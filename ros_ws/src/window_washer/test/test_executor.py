"""ArmExecutor.run_lane against a controller that misbehaves: every failure must end the lane, cancel the goal and block
further motion. The real controller and MoveIt are in tests/system/test_executor.py."""
import ctypes
import gc
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from action_msgs.srv import CancelGoal
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.clock import Clock, ClockType
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.task import Future
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from window_washer import executor
from window_washer.contact_force import JOINTS
from window_washer.executor import ArmError, ArmExecutor, MotionCancelled
from window_washer.stall_guard import goal_tolerances
from window_washer.topics import JOINT_STATES_TOPIC, TRAJECTORY_ACTION
from window_washer.window import Window
from window_washer.wipe_plan import LanePath, WipePlan

pytestmark = pytest.mark.timing      # 0.3 s without joint states end a lane, also when the computer of the test stands still
POC = Path(__file__).resolve().parents[1] / "config" / "poc.yaml"
LANE = SimpleNamespace(name="the lane", t=np.linspace(0, 0.4, 5), q=np.linspace(np.zeros(7), np.full(7, 0.02), 5))


class FakeController(Node):
    """Trajectory action + joint states of an arm that stands at 0. `ends`: the goal's final state, None = never ends."""
    accepts, accept_delay, accepts_cancel, publishes, active, ends, error = True, 0.0, True, True, True, "succeed", 0

    def __init__(self):
        super().__init__("fake_controller")
        self.goals, self.cancelled, self.trajectory = 0, 0, None
        self.frozen = threading.Event()                    # set: it does not answer a goal until it is cleared
        self.running = None                                # (goal handle, time it started, future of how it ended)
        self.pub = self.create_publisher(JointState, JOINT_STATES_TOPIC, 10)
        self.state_pub = self.create_publisher(JointTrajectoryControllerState, "/xarm7_traj_controller/controller_state", 10)
        # steady clock: a step of the wall clock (WSL) would stop the joint states for as long
        self.create_timer(0.02, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        ActionServer(self, FollowJointTrajectory, TRAJECTORY_ACTION, self.execute, goal_callback=self.on_goal,
                     cancel_callback=lambda _: CancelResponse.ACCEPT if self.accepts_cancel else CancelResponse.REJECT)

    def tick(self):
        if self.active:
            self.state_pub.publish(JointTrajectoryControllerState(joint_names=JOINTS))
        if self.publishes:
            self.published = time.monotonic()
            self.pub.publish(JointState(name=JOINTS, position=[0.0] * 7))
        if self.running and not self.running[2].done():
            goal, started, ended = self.running
            if goal.is_cancel_requested:
                self.cancelled += 1
                ended.set_result("canceled")
            elif self.ends and time.monotonic() - started > 0.4:
                ended.set_result(self.ends)

    def on_goal(self, goal):
        time.sleep(self.accept_delay)
        while self.frozen.is_set():
            time.sleep(0.01)
        self.goals, self.goal, self.trajectory = self.goals + 1, goal, goal.trajectory
        return GoalResponse.ACCEPT if self.accepts else GoalResponse.REJECT

    async def execute(self, goal):
        ended = Future()
        self.running = goal, time.monotonic(), ended
        getattr(goal, await ended)()
        return FollowJointTrajectory.Result(error_code=self.error, error_string="tolerance")


@pytest.fixture
def rig():
    gc.collect()       # the ROS objects of the test before: destroying them stops this process for 0.4 s, not in a lane, please
    rclpy.init()
    node = rclpy.create_node("test_executor", cli_args=["--ros-args", "--params-file", str(POC)])
    controller, arm = FakeController(), ArmExecutor(node)
    spinners = [SingleThreadedExecutor(), SingleThreadedExecutor()]
    for spinner, n in zip(spinners, (controller, node), strict=True):
        spinner.add_node(n)
    threads = [threading.Thread(target=spinner.spin, daemon=True) for spinner in spinners]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 10
    while not (arm._action.server_is_ready() and arm._cancel.service_is_ready() and arm._joints[1] is not None
               and arm._controller_seen > 0):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    yield controller, arm
    for spinner in spinners:
        spinner.shutdown()
    rclpy.shutdown()
    for thread in threads:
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


def freeze(seconds):
    """Every Python thread of this process stands still, as if the computer did not run it."""
    ctypes.PyDLL(None).usleep(int(seconds * 1e6))          # PyDLL keeps the GIL


@pytest.mark.parametrize("stall", [0.0, 0.15, 0.3])
def test_joint_states_stop_during_a_lane(rig, monkeypatch, stall):
    """The time until the lane is cancelled counts, not until run_lane returns. Also on a slow computer, where this process
    is late again and again by `stall`."""
    controller, arm = rig
    controller.ends = None
    halted, halt, over = [], arm._halt, threading.Event()
    monkeypatch.setattr(arm, "_halt", lambda reason: (halted.append(time.monotonic()), halt(reason)))

    def silence():
        controller.publishes = False
        while stall and not over.is_set():
            freeze(stall)
            time.sleep(0.005)
    threading.Timer(0.3, silence).start()
    try:
        fails(arm, "no joint states")
    finally:
        over.set()
    noticed = halted[0] - controller.published
    print(f"stalls of {stall} s: silence noticed after {noticed:.2f} s")
    assert 0.3 < noticed < 0.4 + 2.5 * stall
    assert controller.cancelled == 1


def test_a_stall_of_this_process_is_no_silence_of_the_arm(rig):
    controller, arm = rig
    for _ in range(5):
        threading.Timer(0.1, freeze, (0.4,)).start()
        arm.run_lane(LANE)


def test_stop_that_overtakes_the_goal(rig):
    controller, arm = rig
    controller.ends, controller.accept_delay = None, 0.5
    threading.Timer(0.2, arm.stop, ("operator",)).start()  # the controller has not accepted the goal yet
    assert fails(arm, "operator") < 1.5
    assert controller.cancelled == 1


@pytest.mark.parametrize("reason", [None, "too close"])
def test_a_motion_that_another_node_cancels(rig, reason):
    """As safety_monitor does it. Its reason comes on STOP_TOPIC, usually before the motion is reported as cancelled."""
    controller, arm = rig
    controller.ends = None

    def cancel():
        while controller.running is None:
            time.sleep(0.01)
        arm._cancel.call_async(CancelGoal.Request())
        while not controller.cancelled:
            time.sleep(0.01)
        if reason:
            arm.stop(reason)
    threading.Thread(target=cancel, daemon=True).start()
    with pytest.raises(ArmError, match=reason or "the lane: cancelled by another node") as error:
        arm.run_lane(LANE)
    assert isinstance(error.value, MotionCancelled) == (reason is None) and controller.cancelled == 1
    with pytest.raises(ArmError, match="refused: stopped"):
        arm.run_lane(LANE)


def test_controller_that_ignores_the_stop(rig):
    controller, arm = rig
    controller.ends, controller.accepts_cancel = None, False

    def stop_the_running_lane():                           # a stop before the goal is sent needs no confirmation
        while controller.running is None:
            time.sleep(0.01)
        arm.stop("operator")
    threading.Thread(target=stop_the_running_lane, daemon=True).start()
    with pytest.raises(ArmError, match="did NOT confirm the stop: press the emergency stop"):
        arm.run_lane(LANE)


def test_arm_not_at_the_start_of_the_lane(rig):
    controller, arm = rig
    fails(arm, "0.050 rad away", SimpleNamespace(name="the lane", t=LANE.t, q=LANE.q + 0.05))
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


def test_goal_accepted_after_the_failure_does_not_run(rig):
    """The controller was frozen when the goal came. Nobody waits for the answer any more, and still the arm must not move."""
    controller, arm = rig
    controller.ends = None
    controller.frozen.set()
    try:
        with pytest.raises(ArmError, match="has not answered the last goal, the arm may still start: press the emergency stop"):
            arm.run_lane(LANE)
        with pytest.raises(ArmError, match="NOT reset: the controller has not answered"):
            arm.reset()
    finally:
        controller.frozen.clear()
    deadline = time.monotonic() + 10
    while controller.cancelled == 0 or not arm._sent.done():
        assert time.monotonic() < deadline, "the late goal runs"
        time.sleep(0.05)
    assert controller.goals == 1
    controller.ends = "succeed"
    arm.reset()
    arm.run_lane(LANE)


def test_second_stop_during_the_reset_counts(rig):
    _, arm = rig
    arm.stop("operator 1")
    with arm._busy:                                        # a motion that has not ended yet
        with ThreadPoolExecutor() as pool:
            reset = pool.submit(arm.reset)
            time.sleep(0.2)
            arm.stop("operator 2: person in the way")
            arm._busy.release()
            try:
                with pytest.raises(ArmError, match="stopped again during the reset"):
                    reset.result(5)
            finally:
                arm._busy.acquire()
    fails(arm, "operator 1")
    arm.reset()                                            # the failure above is no new stop
    arm.run_lane(LANE)


def plan_rig(arm, monkeypatch):
    """run_plan without MoveIt: a window, and transfers that jump."""
    monkeypatch.setattr(arm, "_check_scene", lambda *_: None)
    monkeypatch.setattr(arm, "move_to", lambda q, on_state: on_state("TRANSFER"))
    arm._window = Window(np.array([0.75, 0.0, 0.45]), np.array([[0.0, 0, -1], [-1, 0, 0], [0, 1, 0]]), 0.8, 1.0)
    return arm._window


def test_run_plan_refuses_an_unsafe_plan(rig, monkeypatch):
    controller, arm = rig
    window = plan_rig(arm, monkeypatch)
    lane = LanePath(0.0, 0.4, -0.4, LANE.t, 50 * LANE.q, np.array([False, True, True, True, False]))
    with pytest.raises(ArmError, match="the plan is not safe: lane 1 of 1 from the left: "):
        arm.run_plan(WipePlan(window, -0.05, (lane,), 1.0))
    assert controller.goals == 0


def test_run_plan_looks_at_the_window_before_every_lane(rig, monkeypatch):
    controller, arm = rig
    window = plan_rig(arm, monkeypatch)
    monkeypatch.setattr(executor, "check_plan", lambda *_: [])
    plan, states = WipePlan(window, -0.05, (LANE, LANE), 1.0), []

    def on_state(*state):
        states.append(state)
        if state == ("LANE", 0):
            arm._window = replace(window, position=window.position - [0.05, 0, 0])
    with pytest.raises(ArmError, match="50 mm away"):
        arm.run_plan(plan, on_state)
    assert states == [("TRANSFER",), ("LANE", 0), ("TRANSFER",)] and controller.goals == 1
    arm.reset()
    with pytest.raises(ArmError, match="50 mm away"):
        arm.run_plan(plan, on_state)
    assert len(states) == 3


def test_no_transfer_without_a_window(rig):
    controller, arm = rig
    with pytest.raises(ArmError, match="no window or board"):
        arm.move_to(np.zeros(7))
    assert controller.goals == 0

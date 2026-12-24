"""wipe_scenario with an arm that only pretends to move, and stand-ins for the other nodes: order of the run, refusals, stops,
force zero, search for the window. With MoveIt and a controller: tests/system/test_wipe_scenario.py."""
from dataclasses import replace
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from window_washer_msgs.msg import Window as WindowMsg

from window_washer import wipe_scenario
from window_washer.contact_force import JOINTS
from window_washer.contact_monitor import ZERO_TIME
from window_washer.executor import ArmError, ArmExecutor, MotionCancelled
from window_washer.lane_planner import plan_wipe
from window_washer.topics import (FORCE_ZERO_SERVICE, NEW_SEARCH_SERVICE, PERCEPTION_RESET_SERVICE, RESET_SERVICE,
                                  START_SERVICE, STATE_TOPIC, STOP_TOPIC)
from window_washer.window_filter import window_from_measurements
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg

POC = Path(__file__).resolve().parents[1] / "config" / "poc.yaml"
WINDOW = window_from_measurements("window", 0.8, 0.32, 0.35, 0.3)
MOVED = replace(WINDOW, position=WINDOW.position + [0.005, 0, 0])
VIEW_POSES = [-0.27, -1.06, -1.07, 1.12, 1.03, 1.38, -0.05, 0.14, -1.41, -1.43, 1.11, 0.64, 1.57, 0.15]

PLANS = {}                      # of the tests so far, one takes seconds


class PretendArm(ArmExecutor):
    """Every motion takes 0.3 s and is noted in `motions`; stops, refusals and the order of a plan are those of ArmExecutor."""

    def __init__(self, node):
        super().__init__(node)
        self.q, self.motions, self.missing, self.standing_since = np.array(node.home_q), [], "", time.monotonic()
        self.cancelled = threading.Event()                  # set: another node cancels the motion at the controller

    def wait_ready(self, timeout=60.0, need_window=True):
        if self.missing or (need_window and self._window is None):
            raise ArmError(self.missing or "no window")

    def _check_scene(self, need_window=True):
        self.wait_ready(need_window=need_window)

    def current_q(self):
        return self.q

    def are_valid(self, qs, need_window=True):
        return [True] * len(qs)

    def _plan_transfer(self, start, goal):
        return JointTrajectory(joint_names=JOINTS, points=[JointTrajectoryPoint(positions=x.tolist()) for x in (start, goal)])

    def _run(self, trajectory, what):
        self.motions.append(what)
        for part in np.linspace(0, 1, 15):
            self._check_not_stopped(what)
            if self.cancelled.is_set():
                raise MotionCancelled(f"{what}: cancelled by another node")
            self.q = np.array(trajectory.points[int(part * (len(trajectory.points) - 1))].positions)
            time.sleep(0.02)
        self.standing_since = time.monotonic()

    def reset(self):
        with self._busy:
            self._stopped = None


class Others:
    """The operator and the nodes around the scenario, which runs in the same process."""

    def __init__(self, *parameters):
        args = [a for p in parameters for a in ("-p", p)]
        rclpy.init(args=["--ros-args", "--params-file", str(POC), *args])
        self.states, self.zeros, self.zero_answers, self.searches, self.nodes = [], [], [], [], {}
        self.executor = MultiThreadedExecutor(12)
        self.operator = self.node("operator")
        self.operator.create_subscription(String, STATE_TOPIC, lambda m: self.states.append(m.data),
                                          QoSProfile(depth=50, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.calls = {name: self.operator.create_client(Trigger, name) for name in (START_SERVICE, RESET_SERVICE)}
        self.stop_pub = self.node("safety_monitor").create_publisher(String, STOP_TOPIC, 10)
        self.window_pub = self.node("window_source").create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS)
        self.stamp = 100
        self.node("contact_monitor").create_service(Trigger, FORCE_ZERO_SERVICE, self.on_zero)
        self.scenario = wipe_scenario.WipeScenario()
        self.executor.add_node(self.scenario)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def node(self, name):
        self.nodes[name] = rclpy.create_node(name, use_global_arguments=False)
        self.executor.add_node(self.nodes[name])
        return self.nodes[name]

    def remove(self, name):
        node = self.nodes.pop(name)
        self.executor.remove_node(node)
        node.destroy_node()

    def on_zero(self, _, response):
        """contact_monitor: the answers of zero_answers one after the other, then success."""
        arm = self.scenario.arm
        self.zeros.append((len(arm.motions), time.monotonic() - arm.standing_since))
        response.message = self.zero_answers.pop(0) if self.zero_answers else ""
        response.success = not response.message
        return response

    def publish_window(self, window=WINDOW, stamp=None):
        self.stamp = self.stamp + 1 if stamp is None else stamp
        msg = to_msg(window)
        msg.header.stamp.sec = self.stamp
        self.window_pub.publish(msg)
        self.until(lambda: self.scenario.window_stamp == (self.stamp, 0) and self.scenario.arm._window is not None)

    def until(self, condition, timeout=10.0):
        end = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < end, f"timeout; states {self.states}, motions {self.scenario.arm.motions}"
            time.sleep(0.005)

    def call(self, name):
        assert self.calls[name].wait_for_service(10)
        answer = self.calls[name].call(Trigger.Request(), timeout_sec=15)
        return answer.success, answer.message

    def start(self, *wait_for, timeout=20.0):
        ok, message = self.call(START_SERVICE)
        assert ok, message
        for state in wait_for:
            self.until(lambda state=state: self.states[-1].startswith(state), timeout)

    def refused(self, reason):
        state, moving = self.states[-1], self.states[-1].startswith("LANE")
        motions = list(self.scenario.arm.motions)
        ok, message = self.call(START_SERVICE)
        assert not ok and reason in message, message
        assert self.states[-1] == state and (moving or self.scenario.arm.motions == motions)

    def close(self):
        self.scenario.halt("the test is over")
        self.scenario.worker.join(10)
        self.executor.shutdown()
        self.thread.join(10)
        for node in (self.scenario, *self.nodes.values()):                             # otherwise the next test hears them
            node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def make(monkeypatch):
    """Starts everything with the given parameters; the plan of WINDOW is computed only once."""
    made = []

    def quick(window, is_valid, arm, press_depth, *args):
        is_valid(np.zeros(7))
        key = press_depth, *window.position
        if key not in PLANS:
            PLANS[key] = plan_wipe(window, lambda q: True, arm, press_depth, *args)
        return PLANS[key]
    assert wipe_scenario.STAND_TIME > ZERO_TIME                                        # real waits only cost time here
    monkeypatch.setattr(wipe_scenario, "STAND_TIME", 0.2)
    monkeypatch.setattr(wipe_scenario, "READ_TIME", 0.0)
    monkeypatch.setattr(wipe_scenario, "ArmExecutor", PretendArm)
    monkeypatch.setattr(wipe_scenario, "plan_wipe", quick)

    def start(*parameters):
        made.append(Others(*parameters))
        return made[-1]
    yield start
    for o in made:
        o.close()


def ready(o):
    """Everything the scenario needs is there, and it knows it."""
    o.publish_window()
    o.until(lambda: o.states and o.scenario.watched() and o.scenario.triggers[FORCE_ZERO_SERVICE].service_is_ready())
    return o


def test_a_run_from_start_to_done(make):
    o = ready(make())
    arm = o.scenario.arm
    o.start("WAIT_CONFIRM")
    assert o.states[-1].startswith("WAIT_CONFIRM: press_depth=-0.0500 coverage=0.") and "notes=" in o.states[-1]
    time.sleep(0.2)
    assert arm.motions == [] and np.allclose(arm.q, o.scenario.home_q)                 # nothing moves before the second start
    o.start("DONE")
    lanes = o.scenario.plan.lanes
    assert len(lanes) == 2
    # whenever the arm stands within the run, the state says that it will move by itself
    zero, plan = "TRANSFER: zeroing the force, the arm will move by itself", "TRANSFER: planning, the arm will move by itself"
    order = [s for i in range(2) for s in (plan, "TRANSFER", zero, f"LANE: {i}, lane {i + 1} of 2 from the left")]
    assert [s for s in o.states if not s.startswith("WAIT")] == ["IDLE", "PLANNING", "TRANSFER: the arm will move by itself", zero,
                                                                    *order, plan, "TRANSFER", "DONE"]
    assert [m.split()[0] for m in arm.motions] == ["transfer", "lane", "transfer", "lane", "transfer"]
    assert np.allclose(arm.q, o.scenario.home_q)
    # the force is zeroed before the first motion and at the approach pose of every lane, after the arm has stood still
    assert [n for n, _ in o.zeros] == [0, 1, 3] and all(rest >= 0.2 for _, rest in o.zeros)
    o.start("WAIT_CONFIRM")                                                            # another run needs its own two starts
    assert len(arm.motions) == 5


def test_dry_run_stops_in_the_corners_until_the_next_start(make):
    o = ready(make("stop_at_corners:=true"))
    arm = o.scenario.arm
    o.start("WAIT_CONFIRM")
    assert "it stops in 4 corners" in wipe_scenario.describe_plan(o.scenario.plan, 0.043, 100, 4)
    for n, corner in enumerate(("TOP LEFT", "BOTTOM LEFT", "TOP RIGHT", "BOTTOM RIGHT"), 1):
        o.start(f"MEASURE: {corner} corner")
        text = o.states[-1]
        assert "should be 50 mm in front of the window" in text and "does NOT move before /wipe/start" in text and "HANDS AWAY" in text
        time.sleep(0.5)                                                                # somebody has a hand in the gap
        assert o.states[-1] == text and len(arm.motions) == n and arm._busy.acquire(blocking=False) is False
    o.remove("safety_monitor")
    o.until(lambda: not o.scenario.watched())
    o.refused("safety_monitor does not run")                                           # the same checks as before every start
    o.stop_pub = o.node("safety_monitor").create_publisher(String, STOP_TOPIC, 10)
    o.until(lambda: o.scenario.watched())
    o.start("DONE")
    assert len(arm.motions) == 5


@pytest.mark.parametrize("leave", ["stop", "reset", "window", "pushed", "silent"])
def test_leaving_a_corner_without_a_start(make, monkeypatch, leave):
    o = ready(make("stop_at_corners:=true"))
    o.start("WAIT_CONFIRM")
    o.start("MEASURE: TOP LEFT")
    if leave == "stop":
        o.stop_pub.publish(String(data="too close"))
        o.until(lambda: o.states[-1] == "STOPPED: too close", 0.5)
    elif leave == "window":
        o.publish_window(MOVED)
        o.until(lambda: o.states[-1] == "STOPPED: /window changed during the run", 0.5)
    elif leave == "pushed":                                                            # somebody leans on the arm, or it creeps
        o.scenario.arm.q = o.scenario.arm.q + 0.004
        time.sleep(0.1)
        assert o.states[-1].startswith("MEASURE")
        o.scenario.arm.q = o.scenario.arm.q + 0.004
        o.until(lambda: o.states[-1] == "STOPPED: the arm moved while it had to stand still", 0.5)
    elif leave == "silent":
        monkeypatch.setattr(o.scenario.arm, "_joints", (time.monotonic(), o.scenario.arm.q))
        monkeypatch.setattr(o.scenario.arm, "current_q", lambda: ArmExecutor.current_q(o.scenario.arm))
        o.until(lambda: o.states[-1].startswith("STOPPED: no joint states for"), 1.0)
    ok, message = o.call(RESET_SERVICE)
    assert ok and o.states[-1] == "IDLE" and not o.scenario.worker.is_alive(), message
    time.sleep(0.4)
    assert o.scenario.arm.motions == ["transfer"]


def test_a_contact_run_does_not_stop_in_the_corners(make):
    o = ready(make("stop_at_corners:=true", "press_depth:=0.005"))
    o.start("WAIT_CONFIRM")
    o.start("DONE")
    assert not any(s.startswith("MEASURE") for s in o.states)


def test_starts_that_are_refused(make):
    o = make()
    o.until(lambda: o.states and o.scenario.watched())
    o.remove("window_source")
    o.until(lambda: not o.scenario.get_publishers_info_by_topic(WINDOW_TOPIC))
    o.refused("exactly one node, not 0")
    for name in ("window_source", "window_manual"):
        o.window_pub = o.node(name).create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS)
    o.publish_window()
    o.until(lambda: len(o.scenario.get_publishers_info_by_topic(WINDOW_TOPIC)) == 2)
    o.refused("not 2 (window_source, window_manual)")
    o.remove("window_source")
    o.until(lambda: len(o.scenario.get_publishers_info_by_topic(WINDOW_TOPIC)) == 1)
    o.node("old_scenario").create_publisher(String, STATE_TOPIC, WINDOW_QOS)
    o.until(lambda: o.scenario.count_publishers(STATE_TOPIC) == 2)
    o.refused("another wipe_scenario runs as well")
    o.remove("old_scenario")
    o.until(lambda: o.scenario.count_publishers(STATE_TOPIC) == 1)
    o.scenario.arm.missing = "no joint states for 1.00 s"
    o.refused("no joint states")
    o.scenario.arm.missing = ""
    o.start("WAIT_CONFIRM")
    o.scenario.arm.missing = "window_frame_top is 5 mm off in MoveIt's scene"          # the same checks before the arm moves
    o.refused("in MoveIt's scene")
    o.scenario.arm.missing = ""
    o.remove("safety_monitor")
    o.until(lambda: not o.scenario.watched())
    o.refused("safety_monitor does not run")


@pytest.mark.parametrize("first", ["the reason", "the cancellation", "the stopped motion"])
def test_the_reason_of_a_stop_comes_first_in_the_state(make, first):
    """safety_monitor cancels the motion when it hears of a stop. This node may hear of the cancellation before the reason."""
    o = ready(make())
    o.start("WAIT_CONFIRM")
    ok, message = o.call(START_SERVICE)
    assert ok and message == "the arm moves: dry run, off the surface"
    o.until(lambda: o.scenario.arm.motions)
    if first == "the stopped motion":                                                  # the executor heard of the stop first
        o.scenario.halt("transfer: stopped (too close)", cancelled=True)
        o.until(lambda: o.states[-1] == "STOPPED: transfer: stopped (too close)")
        o.stop_pub.publish(String(data="too close"))
        shown = "STOPPED: too close"
    elif first == "the reason":
        o.stop_pub.publish(String(data="too close"))
        shown = "STOPPED: too close"
        o.until(lambda: o.states[-1] == shown)
        o.scenario.halt("transfer: cancelled by another node", cancelled=True)         # what the motion's thread reports then
    else:
        o.scenario.arm.cancelled.set()
        o.until(lambda: o.states[-1] == "STOPPED: transfer: cancelled by another node")
        time.sleep(0.5)                                                                # far later than the executor waits for it
        o.stop_pub.publish(String(data="too close"))
        shown = "STOPPED: too close; transfer: cancelled by another node"
    o.until(lambda: o.states[-1] == shown)
    o.until(lambda: not o.scenario.worker.is_alive())
    o.stop_pub.publish(String(data="another reason"))                                  # the first one stays
    time.sleep(0.3)
    assert o.states[-1] == shown and len(o.scenario.arm.motions) == 1
    o.refused("stopped (too close")
    o.scenario.arm.cancelled.clear()
    assert o.call(RESET_SERVICE)[0] and o.states[-1] == "IDLE"


def test_refused_while_it_runs_and_after_a_stop(make):
    o = ready(make())
    o.start("WAIT_CONFIRM")
    o.start("LANE: 0")
    o.refused("the run is going on (LANE: 0, lane 1 of 2 from the left)")
    ok, message = o.call(RESET_SERVICE)
    assert not ok and STOP_TOPIC in message
    o.stop_pub.publish(String(data="too much force"))
    o.until(lambda: o.states[-1] == "STOPPED: too much force", 0.5)
    motions = list(o.scenario.arm.motions)
    o.refused("stopped (too much force)")
    assert o.call(RESET_SERVICE)[0] and o.states[-1] == "IDLE"
    time.sleep(0.4)
    assert o.scenario.arm.motions == motions                                           # neither the stop nor the reset moves it
    o.start("WAIT_CONFIRM")
    assert o.call(RESET_SERVICE)[0] and o.states[-1] == "IDLE"                         # the operator does not want this plan


@pytest.mark.parametrize("state", ["WAIT_CONFIRM", "MEASURE"])
def test_a_second_start_is_refused_and_never_runs_later(make, monkeypatch, state):
    """The operator calls twice, and the first call is refused after a while: nothing may move after that answer."""
    o = ready(make("stop_at_corners:=true"))
    o.start("WAIT_CONFIRM")
    if state == "MEASURE":
        o.start("MEASURE")
    before, motions = list(o.states), list(o.scenario.arm.motions)

    def slow(searching):
        time.sleep(0.5)
        monkeypatch.setattr(o.scenario, "check_parts", lambda searching: None)         # the next one would be accepted
        raise ArmError("part missing")
    monkeypatch.setattr(o.scenario, "check_parts", slow)
    first = o.calls[START_SERVICE].call_async(Trigger.Request())
    time.sleep(0.2)
    t = time.monotonic()
    others = [o.calls[START_SERVICE].call_async(Trigger.Request()) for _ in range(3)]
    o.until(lambda: all(c.done() for c in others))
    assert time.monotonic() - t < 0.25 and not first.done()
    assert {(c.result().success, c.result().message) for c in others} == {(False, "NOT started: another start is being handled")}
    o.until(first.done)
    assert first.result().message == "NOT started: part missing"
    time.sleep(0.5)
    assert (o.states, o.scenario.arm.motions) == (before, motions)


def test_a_start_counts_only_after_the_time_to_read(make, monkeypatch):
    o = make("stop_at_corners:=true")
    monkeypatch.setattr(wipe_scenario, "READ_TIME", 1.0)
    ready(o)
    for state, reason in (("WAIT_CONFIRM", "read the plan first"), ("MEASURE: TOP LEFT", "look at the arm first"),
                          ("MEASURE: BOTTOM LEFT", "look at the arm first")):
        o.start(state)
        t = time.monotonic()
        o.refused(reason)
        time.sleep(max(0.0, t + 0.8 - time.monotonic()))
        o.refused(reason)
        time.sleep(0.4)


@pytest.mark.parametrize("depth, refused", [(-0.0001, True), (-0.0099, True), (-0.01, False)])
def test_a_dry_run_that_may_touch_is_neither(make, depth, refused):
    o = ready(make(f"press_depth:={depth}"))
    o.start("STOPPED" if refused else "WAIT_CONFIRM")
    if refused:
        assert "the blade may touch the window" in o.states[-1] and not any(s.startswith("WAIT") for s in o.states)


def test_the_press_depth_is_the_one_of_the_plan(make):
    o = ready(make())
    o.start("WAIT_CONFIRM")
    o.scenario.set_parameters([Parameter("press_depth", value=0.005)])
    o.refused("press_depth is now 0.005, the plan was made for -0.05")
    assert o.call(RESET_SERVICE)[0]
    o.start("WAIT_CONFIRM: press_depth=0.0050")


def test_a_plan_that_is_not_safe_is_never_offered(make):
    o = ready(make("press_depth:=0.007"))                                              # more than max_press_depth
    o.start("STOPPED: the plan is not safe: press depth 7.0 mm is more than 6.0 mm")
    assert not any(s.startswith("WAIT_CONFIRM") for s in o.states) and o.scenario.arm.motions == []


def test_stop_while_planning(make, monkeypatch):
    """The real planner computes for seconds: the callbacks must answer meanwhile."""
    monkeypatch.setattr(wipe_scenario, "plan_wipe", plan_wipe)
    o = ready(make())
    o.start("PLANNING")
    time.sleep(0.3)
    o.refused("the run is going on (PLANNING)")
    t = time.monotonic()
    o.stop_pub.publish(String(data="operator"))
    o.until(lambda: o.states[-1] == "STOPPED: operator", 2.0)
    took = time.monotonic() - t
    assert o.call(RESET_SERVICE)[0] and o.states[-1] == "IDLE"
    print(f"\nstopped {took:.3f} s, reset {time.monotonic() - t:.3f} s after the stop message")
    assert took < 0.5 and not o.scenario.worker.is_alive()
    o.start("WAIT_CONFIRM")


@pytest.mark.parametrize("when, needed", [("WAIT_CONFIRM", "WAIT_CONFIRM"), ("LANE: 0", "STOPPED: /window changed")])
def test_window_that_changes(make, when, needed):
    o = ready(make())
    o.start("WAIT_CONFIRM")
    if when != "WAIT_CONFIRM":
        o.start(when)
    o.publish_window()                                                                 # the same window again: nothing happens
    time.sleep(0.1)
    assert not o.states[-1].startswith(("PLANNING", "STOPPED"))
    before = len(o.states)
    o.publish_window(MOVED)
    o.until(lambda: len(o.states) > before and o.states[-1].startswith(needed))
    if when == "WAIT_CONFIRM":                                                         # planned again, and asked again
        assert o.states[before] == "PLANNING" and o.scenario.plan.window.position[0] == pytest.approx(0.805)
        assert o.scenario.arm.motions == []


def test_nobody_watches_any_more(make):
    o = ready(make())
    o.start("WAIT_CONFIRM")
    o.start("LANE: 0")
    o.remove("safety_monitor")
    o.until(lambda: o.states[-1] == "STOPPED: safety_monitor is gone: nobody watches the arm", 2.0)


def test_a_blade_on_the_surface_first_goes_straight_back(make):
    o = ready(make("press_depth:=0.005"))
    arm = o.scenario.arm
    o.start("WAIT_CONFIRM")
    lane = o.scenario.plan.lanes[0]
    o.start("LANE: 0")
    o.until(lambda: len(arm.motions) == 2)
    o.stop_pub.publish(String(data="operator"))
    o.until(lambda: o.states[-1].startswith("STOPPED"))
    arm.q = lane.q[len(lane.q) // 2]                                                   # pressed, in the middle of the lane
    assert o.scenario.arm.gap() == pytest.approx(-0.005, abs=1e-3)
    assert o.call(RESET_SERVICE)[0]
    o.start("WAIT_CONFIRM")
    assert len(arm.motions) == 2                                                       # planned with the blade on the surface
    zeros = len(o.zeros)
    o.start("DONE")
    assert arm.motions[2:4] == ["way back from the surface", "transfer"]
    assert o.zeros[zeros][0] == 3                                                      # zeroed after it, not on the surface


@pytest.mark.parametrize("depth, answers, end", [
    (0.005, ["not zeroed: only 3 joint states with efforts, 20 needed", "not zeroed: the arm is moving (0.010 rad)"], "DONE"),
    (0.005, ["", "", "not zeroed: the normal force is 9.0 N: is the blade touching?"], "STOPPED: the contact force cannot be measured: "
     "not zeroed: the normal force is 9.0 N"),
    (-0.05, ["", "not zeroed: the normal force is 9.0 N: is the blade touching?"], "STOPPED: the contact force cannot"),
    (-0.05, ["not zeroed: measured torques do not fit the model"], "DONE")])
def test_force_zero(make, depth, answers, end):
    o = ready(make(f"press_depth:={depth}"))
    o.start("WAIT_CONFIRM")
    o.zero_answers = list(answers)
    o.start()
    o.until(lambda: o.states[-1].startswith(("DONE", "STOPPED")), 30)
    assert o.states[-1].startswith(end)
    lanes = [m for m in o.scenario.arm.motions if m.startswith("lane")]
    assert len(lanes) == (2 if end == "DONE" else 0)                                   # no lane after the bad answer
    if "do not fit" in answers[0]:
        assert len(o.zeros) == 1                                                       # a dry run does not ask again


def test_contact_needs_the_force(make):
    o = ready(make("press_depth:=0.0"))
    o.start("WAIT_CONFIRM")
    text = wipe_scenario.describe_plan(o.scenario.plan, *o.scenario.transfers(o.scenario.plan))
    assert "TOUCH the window: pressed 0.0 mm into it in the lanes, at least 13 mm in front of it between them" in text
    o.zero_answers = ["not zeroed: measured torques do not fit the model"]
    o.refused("do not fit the model")
    o.zero_answers = ["not zeroed: only 0 joint states with efforts"] * 10
    o.refused("only 0 joint states")
    o.remove("contact_monitor")
    o.until(lambda: not o.scenario.triggers[FORCE_ZERO_SERVICE].service_is_ready())
    o.refused(f"nobody offers {FORCE_ZERO_SERVICE}")


def camera(make, monkeypatch, on_search):
    """A scenario with window_from:=camera whose perception and window_gate are here."""
    monkeypatch.setattr(wipe_scenario, "VIEW_TIME", 0.3)
    monkeypatch.setattr(wipe_scenario, "LAST_VIEW_TIME", 1.0)
    o = make("window_from:=camera", f"view_poses:={VIEW_POSES}")

    def answer(name):
        def callback(_, response):
            o.searches.append((name, len(o.scenario.arm.motions)))
            response.success, response.message = on_search(name)
            return response
        return callback
    o.perception = o.node("perception")
    o.perception.create_service(Trigger, PERCEPTION_RESET_SERVICE, answer("perception"))
    o.node("window_gate").create_service(Trigger, NEW_SEARCH_SERVICE, answer("window_gate"))
    o.until(lambda: o.states and o.scenario.watched()
            and all(o.scenario.triggers[n].service_is_ready() for n in (PERCEPTION_RESET_SERVICE, NEW_SEARCH_SERVICE)))
    return o


def test_search_finds_the_window(make, monkeypatch):
    o = camera(make, monkeypatch, lambda name: (True, "searching"))
    arm = o.scenario.arm
    o.publish_window(replace(WINDOW, position=WINDOW.position + [0, 0.1, 0]))           # of an earlier search
    o.start("SEARCHING")
    o.until(lambda: len(arm.motions) == 2)                                             # at the last pose
    assert o.searches == [("perception", 0), ("window_gate", 0)]
    o.publish_window(stamp=50)                                                         # the clock went back meanwhile
    o.until(lambda: o.states[-1].startswith("WAIT_CONFIRM"))
    assert np.allclose(o.scenario.plan.window.position, WINDOW.position)
    assert np.allclose(arm.q, VIEW_POSES[7:]) and arm.motions == ["way to the view pose"] * 2
    o.start("DONE")
    assert "SEARCHING: looking from view pose 2 of 2, the arm will move by itself" in o.states
    assert [s for s in o.states if not s.startswith("SEARCHING")][:2] == ["IDLE", "PLANNING"]


def test_search_without_a_window(make, monkeypatch):
    o = camera(make, monkeypatch, lambda name: (True, "searching"))
    arm, log = o.scenario.arm, o.perception.get_logger()
    o.start("SEARCHING")
    o.until(lambda: len(arm.motions) == 2)
    for _ in range(3):
        log.info("no window yet, 2 views: bottom edge of the window not seen yet")
        time.sleep(0.1)
    o.until(lambda: o.states[-1].startswith("STOPPED: no window found: "))
    assert "perception says: no window yet, 2 views: bottom edge of the window not seen yet" in o.states[-1]
    assert np.allclose(arm.q, o.scenario.home_q) and len(arm.motions) == 3             # home again
    o.publish_window()                                                                 # a window that comes now changes nothing
    assert o.call(RESET_SERVICE)[0] and o.states[-1] == "IDLE"


def test_search_that_cannot_begin(make, monkeypatch):
    o = camera(make, monkeypatch, lambda name: (name == "perception", "refused: the arm is wiping"))
    o.start("STOPPED: no search: refused: the arm is wiping")
    assert o.scenario.arm.motions == []
    assert o.call(RESET_SERVICE)[0]
    o.scenario.arm.q = o.scenario.home_q + [0, 1.0, 0, 0, 0, 0, 0]                      # the arm reaches 0.6 m and more ahead
    o.remove("window_gate")
    o.until(lambda: not o.scenario.triggers[NEW_SEARCH_SERVICE].service_is_ready())
    o.refused(f"nobody offers {NEW_SEARCH_SERVICE}")


def test_search_stays_behind_the_nearest_possible_surface(make, monkeypatch):
    o = camera(make, monkeypatch, lambda name: (True, "searching"))
    o.scenario.arm.q = np.array(o.scenario.home_q) + [0, 0.9, 0, 0, 0, 0, 0]
    o.start("STOPPED: the way to the view pose is not free: the arm or the tool holder is")
    assert o.scenario.arm.motions == []

"""wipe_scenario: one wiping run from start to end. It only joins the other parts and publishes the state (STATE_TOPIC).

    IDLE --start--> [SEARCHING] --> PLANNING --> WAIT_CONFIRM --start--> TRANSFER, LANE 0, TRANSFER, ... TRANSFER home --> DONE
    any state --stop message or any error--> STOPPED --reset--> IDLE

The arm moves only in SEARCHING, TRANSFER and LANE, and each of the two phases with motion begins with a call of START_SERVICE by
the operator. In a dry run with stop_at_corners it also stands in the state MEASURE in each corner of the surface, until the next start. window_from:=camera: the first start sends the arm through the view poses until perception finds the window.
window_from:=topic: /window is there already (simulation, or measured by hand), the first start only plans.

START_SERVICE refuses, with the reason and without changing anything, when a part that the run relies on is missing.
STOPPED: the arm holds its position and nothing moves again before RESET_SERVICE, which itself never moves the arm, and a new
start. If the blade is close to the surface then, the first motion after that start goes slowly straight back from it.

    ros2 run window_washer wipe_scenario --ros-args --params-file <share>/window_washer/config/poc.yaml
"""
import os
import threading
import time
import traceback

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3
from rcl_interfaces.msg import Log
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import ColorRGBA, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.executor import NEAR, OFF_SURFACE, ArmError, ArmExecutor, MotionCancelled
from window_washer.kinematics import ArmKinematics
from window_washer.lane_planner import PlanningError, plan_wipe
from window_washer.run_log import format_plan
from window_washer.safety import CLEARANCE, SafetyModel, check_plan, check_transfer, lane_velocities
from window_washer.safety_monitor import read_limits
from window_washer.simple_paths import joint_line
from window_washer.strokes import BLADE_LENGTH
from window_washer.topics import (BY_ITSELF, DONE, FORCE_ZERO_SERVICE, IDLE, LANE, MEASURE, MOVING_STATES, NEW_SEARCH_SERVICE,
                                  PERCEPTION_RESET_SERVICE, PLAN_MARKERS_TOPIC, PLANNING, RESET_SERVICE, SEARCHING,
                                  START_SERVICE, STATE_TOPIC, STOP_TOPIC, STOPPED, TRANSFER, WAIT_CONFIRM, format_state)
from window_washer.window import Window, quat_xyzw_from_matrix
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg

SAME_WINDOW = 0.001             # [m] a corner of /window may differ by this and it is still the same window
VIEW_TIME, LAST_VIEW_TIME = 3.0, 60.0   # [s] at a view pose, at the last one: window_gate needs 30 results within 60 s
READ_TIME = 3.0                 # [s] in WAIT_CONFIRM and MEASURE before a start counts: nobody has read the plan or left the gap sooner
MOVED = 0.005                   # [rad] any joint: more than this and the arm does not stand still in MEASURE
STAND_TIME = 1.2                # [s] the arm stands still before the force is zeroed (contact_monitor averages 1 s)
ZERO_TRIES = 5
DETOUR = 1.6                    # way of the TCP in a transfer / straight line, for the estimated duration only
# While the window is searched nobody knows where it is. The view poses are made for surfaces from 0.6 m on: the arm stays behind that.
NEAREST_SURFACE = Window(np.array([0.6, 0.0, 0.45]), np.array([[0.0, 0, -1], [-1, 0, 0], [0, 1, 0]]), 1.2, 1.2, "link_base")


class WipeScenario(Node):
    def __init__(self):
        super().__init__("wipe_scenario")
        self.limits = read_limits(self)                     # ValueError without config/poc.yaml
        for name in ("press_depth", "approach_dist", "wipe_speed"):
            self.declare_parameter(name, Parameter.Type.DOUBLE)
        self.declare_parameter("stop_at_corners", False)
        self.home_q = np.array(self.declare_parameter("home_q", Parameter.Type.DOUBLE_ARRAY).value, float)
        source = self.declare_parameter("window_from", "topic").value
        if source not in ("topic", "camera"):
            raise ValueError(f"window_from must be topic or camera, not {source!r}")
        self.camera = source == "camera"
        self.view_poses = np.reshape(self.declare_parameter("view_poses", Parameter.Type.DOUBLE_ARRAY).value or [], (-1, 7))
        if self.camera and not len(self.view_poses):
            raise ValueError("window_from:=camera needs view_poses (config/poc.yaml)")

        model = os.path.join(get_package_share_directory("window_washer_description"), "mjcf", "xarm7_tool.xml")
        self.arm, self.kinematics, self.safety = ArmExecutor(self), ArmKinematics(model), SafetyModel(model)
        self.state, self.detail, self.state_since = "", "", 0.0
        self.reason_missing = False                         # STOPPED, but why is not known yet, see halt()
        self.starting = threading.Lock()                    # held while a start is handled
        self.lock = threading.RLock()                       # of the state, the window and the plan
        self.window = self.window_stamp = self.plan = None
        self.worker = threading.Thread()                    # runs one phase of the run, see begin()
        self.heard = {}                                     # last log line of perception and window_gate
        self.state_pub = self.create_publisher(String, STATE_TOPIC, WINDOW_QOS)
        self.marker_pub = self.create_publisher(MarkerArray, PLAN_MARKERS_TOPIC, WINDOW_QOS)
        self.set_state(IDLE)

        # a group each: a start that waits for an answer must not keep a stop or a reset waiting
        group = MutuallyExclusiveCallbackGroup
        self.create_subscription(String, STOP_TOPIC, lambda m: self.halt(m.data or "stop without a reason"), 10, callback_group=group())
        self.create_subscription(WindowMsg, WINDOW_TOPIC, self.on_window, WINDOW_QOS, callback_group=group())
        self.create_subscription(Log, "/rosout", self.on_log, 100, callback_group=group())
        # reentrant: a second start is refused at once. In a queue it would run later, when nobody expects it
        self.create_service(Trigger, START_SERVICE, self.on_start, callback_group=ReentrantCallbackGroup())
        self.create_service(Trigger, RESET_SERVICE, self.on_reset, callback_group=group())
        self.create_timer(0.2, self.watch, group(), Clock(clock_type=ClockType.STEADY_TIME))
        answers = ReentrantCallbackGroup()
        self.triggers = {name: self.create_client(Trigger, name, callback_group=answers)
                         for name in (FORCE_ZERO_SERVICE, NEW_SEARCH_SERVICE, PERCEPTION_RESET_SERVICE)}

    # ------------------------------------------------------------------------------------------------ state

    def set_state(self, state, detail=""):
        """Publish a new state. ArmError if the run was stopped meanwhile: only reset leads out of STOPPED."""
        with self.lock:
            if self.state == STOPPED and state not in (IDLE, STOPPED):
                raise ArmError(self.detail)
            self.state, self.detail, self.state_since = state, str(detail), time.monotonic()
            self.state_pub.publish(String(data=format_state(state, detail)))
            self.get_logger().info(f"--- {format_state(state, detail)}")

    def halt(self, reason, cancelled=False):
        """STOPPED from any state and any thread: the arm holds its position until the operator's reset and start.
        cancelled: only the word of the motion, that another node cancelled it or that the executor was stopped. Both hear of a stop
        on their own, and the message with the reason can reach this node later. It is put in front then, whenever it comes."""
        with self.lock:
            if self.state != STOPPED:
                self.reason_missing = cancelled
                self.set_state(STOPPED, reason)             # at once: safety_monitor repeats its alarm until it sees this
            elif self.reason_missing and not cancelled and reason != self.detail:
                self.reason_missing = False
                self.set_state(STOPPED, reason if f"stopped ({reason})" in self.detail else f"{reason}; {self.detail}")
            self.arm.stop(reason)

    def begin(self, phase, state, detail="", unless=lambda: False):
        """Publish `state` and run `phase` in its own thread, so that the callbacks stay free. Every error in it stops the run.
        Both under the lock: whoever comes second sees the new state and cannot begin another phase."""
        def run():
            try:
                phase()
            except Exception as e:                          # also a defect in the code must stop the arm
                if not isinstance(e, (ArmError, PlanningError, ValueError)):
                    self.get_logger().error(traceback.format_exc())
                self.halt(str(e) or type(e).__name__, cancelled=isinstance(e, MotionCancelled) or ": stopped (" in str(e))
        with self.lock:
            if unless():
                raise ArmError(f"the state changed meanwhile ({format_state(self.state, self.detail)}), look at it and try again")
            self.set_state(state, detail)
            self.worker = threading.Thread(target=run, daemon=True)
            self.worker.start()

    def wait(self, seconds, until=lambda: False):
        """Let the arm stand for `seconds` or until the condition holds, returns whether it does. ArmError after a stop."""
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            if self.state == STOPPED:
                raise ArmError(self.detail)
            time.sleep(0.02)
        return until()

    # ------------------------------------------------------------------------------------------------ callbacks

    def on_start(self, _, response):
        if not self.starting.acquire(blocking=False):
            response.message = "NOT started: another start is being handled"
            return response
        try:
            response.message = self.start()
            response.success = True
        except ArmError as e:
            response.message = f"NOT started: {e}"
            self.get_logger().error(response.message)
        finally:
            self.starting.release()
        return response

    def start(self):
        """What a start does in the present state; returns the answer for the operator. ArmError = refused, nothing changed."""
        with self.lock:
            state, plan, age = self.state, self.plan, time.monotonic() - self.state_since
        if state == STOPPED:
            raise ArmError(f"stopped ({self.detail}). Remove the cause, then call {RESET_SERVICE}")
        if state not in (IDLE, DONE, WAIT_CONFIRM, MEASURE):
            raise ArmError(f"the run is going on ({format_state(state, self.detail)})")
        if state in (WAIT_CONFIRM, MEASURE) and age < READ_TIME:
            raise ArmError(f"{'read the plan' if state == WAIT_CONFIRM else 'look at the arm'} first, a start counts {READ_TIME:.0f} s "
                           f"after {state} began")
        changed = lambda: self.state != state or self.plan is not plan
        self.check_parts(searching=self.camera and state in (IDLE, DONE))
        if state == MEASURE:
            with self.lock:
                if changed():
                    raise ArmError(f"the state changed meanwhile ({format_state(self.state, self.detail)})")
                self.set_state(TRANSFER, BY_ITSELF)         # stand_to_measure() waits for this
            return "the arm moves on"
        if state == WAIT_CONFIRM:
            press_depth = self.get_parameter("press_depth").value
            if press_depth != plan.press_depth:
                raise ArmError(f"press_depth is now {press_depth}, the plan was made for {plan.press_depth}: call {RESET_SERVICE} and plan "
                               "again")
            if plan.press_depth >= 0 and self.arm.gap() > OFF_SURFACE:
                self.zero_force(contact=True)
            self.begin(self.wipe, TRANSFER, BY_ITSELF, unless=changed)
            return "the arm wipes" if plan.press_depth >= 0 else "the arm moves: dry run, off the surface"
        if self.camera:
            # TRANSFER for the way back from the surface, see ArmExecutor.back_off: safety_monitor then accepts the force it starts with
            self.begin(self.search, TRANSFER if self.arm.gap() < NEAR else SEARCHING, BY_ITSELF, unless=changed)
            return "the arm searches the window"
        self.begin(self.make_plan, PLANNING, unless=changed)
        return "planning, the arm stands"

    def on_reset(self, _, response):
        """Clears a stop, or drops a plan that the operator does not want. Never moves the arm."""
        if self.state in (*MOVING_STATES, PLANNING):
            response.message = f"the run is going on ({self.state}): to stop it, publish a reason on {STOP_TOPIC}"
            return response
        if self.state == MEASURE:
            self.halt("reset by the operator")              # ends the run, which waits in stand_to_measure()
        self.worker.join(5.0) if self.worker.is_alive() else None
        try:
            with self.lock:                                 # a stop that comes now waits and then counts for the new state
                if self.worker.is_alive():
                    raise ArmError("the stopped run has not ended yet, call reset again")
                self.arm.reset()
                self.plan = None
                self.marker_pub.publish(MarkerArray(markers=[Marker(action=Marker.DELETEALL)]))
                self.set_state(IDLE)
            response.success, response.message = True, "reset, the arm did not move"
        except ArmError as e:
            response.message = str(e)
            self.get_logger().error(f"NOT reset: {e}")
        return response

    def on_window(self, msg):
        try:
            window = from_msg(msg)
        except ValueError as e:
            return self.get_logger().error(f"{WINDOW_TOPIC} ignored: {e}")
        with self.lock:
            old, self.window_stamp = self.window, (msg.header.stamp.sec, msg.header.stamp.nanosec)
            same = (old is not None and old.kind == window.kind and old.frame_id == window.frame_id
                    and np.abs(window.corners() - old.corners()).max() < SAME_WINDOW)
            if same and self.state != SEARCHING:
                return
            self.window = window
            if self.state in (TRANSFER, LANE, MEASURE):
                self.halt(f"{WINDOW_TOPIC} changed during the run")
            elif self.state == WAIT_CONFIRM:                # PLANNING notices it itself
                self.get_logger().warn(f"{WINDOW_TOPIC} changed: planning again")
                self.begin(self.make_plan, PLANNING)

    def on_log(self, msg):
        if msg.name in ("perception", "window_gate"):
            self.heard[msg.name] = msg.msg

    def watch(self):
        if self.state in MOVING_STATES and not self.watched():
            self.halt("safety_monitor is gone: nobody watches the arm")

    # ------------------------------------------------------------------------------------------------ before a start

    def watched(self):
        return any(p.node_name == "safety_monitor" for p in self.get_publishers_info_by_topic(STOP_TOPIC))

    def check_parts(self, searching):
        """ArmError if a part that the run relies on is missing."""
        sources = [p.node_name for p in self.get_publishers_info_by_topic(WINDOW_TOPIC)]
        if len(sources) > 1 or not (sources or searching):
            raise ArmError(f"{WINDOW_TOPIC} must come from exactly one node, not {len(sources)} ({', '.join(sources) or 'none runs'})")
        if self.count_publishers(STATE_TOPIC) != 1:         # left over from an earlier launch: both would drive the arm
            raise ArmError(f"another wipe_scenario runs as well ({self.count_publishers(STATE_TOPIC)} publishers on {STATE_TOPIC})")
        if not self.watched():
            raise ArmError(f"safety_monitor does not run (no publisher on {STOP_TOPIC})")
        needed = [NEW_SEARCH_SERVICE, PERCEPTION_RESET_SERVICE] if searching else []
        if self.get_parameter("press_depth").value >= 0:
            needed.append(FORCE_ZERO_SERVICE)               # contact only with a known force
        missing = [name for name in needed if not self.triggers[name].service_is_ready()]
        if missing:
            raise ArmError(f"nobody offers {', '.join(missing)}")
        self.arm.wait_ready(2.0, need_window=not searching)     # joint states, controller, MoveIt and its scene
        if self.window is None and not searching:
            raise ArmError(f"no window on {WINDOW_TOPIC} yet")

    def call(self, name):
        """(success, message) of a Trigger service."""
        client = self.triggers[name]
        if not client.service_is_ready():
            return False, f"{name} is not running"
        try:
            answer = client.call(Trigger.Request(), timeout_sec=5.0)
        except TimeoutError:
            return False, f"{name} does not answer"
        return answer.success, answer.message

    def zero_force(self, contact):
        """Tell contact_monitor that the blade is in the air: the force counts from here. Returns whether that worked. ArmError if
        it did not and the blade is to touch the surface, or if it seems to touch something already."""
        for _ in range(ZERO_TRIES):
            self.wait(STAND_TIME)
            done, why = self.call(FORCE_ZERO_SERVICE)
            if done or not ("joint states" in why or "is moving" in why):
                break
        if not done and (contact or "is the blade touching?" in why):
            raise ArmError(f"the contact force cannot be measured: {why}")
        if not done:
            self.get_logger().warn(f"dry run WITHOUT force measurement: {why}")
        return done

    # ------------------------------------------------------------------------------------------------ the phases

    def search(self):
        """The arm goes through the view poses until window_gate publishes a window that is newer than the last one."""
        self.arm.back_off()                                 # if the last run was stopped with the blade on or near the surface
        self.set_state(SEARCHING)
        self.wait(0.3)                                      # window_gate refuses a search in TRANSFER: it has to hear of the new state
        old = self.window_stamp
        for name in (PERCEPTION_RESET_SERVICE, NEW_SEARCH_SERVICE):
            done, why = self.call(name)
            if not done:
                raise ArmError(f"no search: {why}")
        self.heard.clear()
        found = lambda: self.window_stamp != old
        if self.window is None:
            self.go_straight(self.home_q)
        else:
            self.arm.move_to(self.home_q, lambda _, detail="": self.set_state(SEARCHING, detail))     # around the old window
        for i, q in enumerate(self.view_poses, 1):
            self.go_straight(q)
            self.set_state(SEARCHING, f"looking from view pose {i} of {len(self.view_poses)}, {BY_ITSELF}")
            if self.wait(VIEW_TIME if i < len(self.view_poses) else LAST_VIEW_TIME, until=found):
                self.set_state(PLANNING)
                return self.make_plan()
        self.go_straight(self.home_q)
        raise ArmError("no window found: " + ("; ".join(f"{k} says: {v}" for k, v in self.heard.items()) or "perception says nothing"))

    def go_straight(self, q):
        """Straight in the joints, as the view poses were tested: a planner might make a detour through a window it does not know."""
        t, path = joint_line(self.arm.current_q(), q, self.safety, self.arm.transfer_speed, self.limits.max_joint_speed)
        if len(t) < 2:
            return
        problems = check_transfer(t, path, lane_velocities(t, path), NEAREST_SURFACE, self.limits, self.safety)
        if not all(self.arm.are_valid([*path[::5], path[-1]], need_window=False)):
            problems.append("MoveIt sees a collision or a joint limit")
        if problems:
            raise ArmError(f"the way to the view pose is not free: {'; '.join(problems)}. Move the arm by hand, best to home_q")
        self.arm.run_path(t, path, "way to the view pose")

    def make_plan(self):
        """PLANNING -> WAIT_CONFIRM. The arm stands. Starts again whenever /window changes."""
        while True:
            window = self.window
            try:
                self.arm.wait_ready(10.0)                   # scene_objects needs a moment to give a new window to MoveIt
                plan = self.checked_plan(window)
            except ArmError:
                self.wait(0.5, until=lambda window=window: self.window is not window)
                if self.window is window:
                    raise
                continue
            with self.lock:
                if self.window is window:
                    self.plan = plan
                    self.marker_pub.publish(plan_markers(plan))
                    self.get_logger().info(describe_plan(plan, *self.transfers(plan), len(self.stops_at_corners(plan)) * 2)
                                           + (f"\n  FIRST the arm goes straight back from the {window.kind}, up to 5 cm" if self.arm.gap() < NEAR else ""))
                    return self.set_state(WAIT_CONFIRM, format_plan(plan.press_depth, plan.coverage, plan.notes))

    def checked_plan(self, window):
        def is_valid(q):
            if self.state == STOPPED or self.window is not window:
                raise ArmError(self.detail or f"{WINDOW_TOPIC} changed")
            return self.arm.is_valid(q)
        press_depth, speed, approach = (self.get_parameter(n).value for n in ("press_depth", "wipe_speed", "approach_dist"))
        if -CLEARANCE < press_depth < 0:                    # neither: no force is needed, but an error of the window makes it touch
            raise ArmError(f"press_depth {press_depth}: the blade may touch the {window.kind}. Use {-CLEARANCE} or less for a dry run, 0.0 or "
                           "more for contact")
        plan = plan_wipe(window, is_valid, self.kinematics, press_depth, speed, self.home_q, approach)
        problems = check_plan(plan, self.limits, self.safety)
        if not is_valid(self.home_q):
            problems.append("the arm cannot go home afterwards: MoveIt sees a collision in home_q")
        if self.arm.gap() >= NEAR and not is_valid(self.arm.current_q()):
            problems.append("MoveIt sees a collision where the arm stands now: move it by hand, best to home_q")
        if problems:
            raise ArmError(f"the plan is not safe: {'; '.join(problems)}")
        return plan

    def transfers(self, plan):
        """(smallest distance [m] of the transfers from the surface, estimated seconds of the run). The lanes are timed, the
        transfers are planned only when they are needed."""
        ends = [self.arm.current_q(), *(q for lane in plan.lanes for q in (lane.q[0], lane.q[-1])), self.home_q]
        gap = min(self.arm.transfer_gap(a, b) for a, b in zip(ends[::2], ends[1::2], strict=True))
        p, _ = self.kinematics.fk(ends)
        way = np.linalg.norm(p[1::2] - p[::2], axis=1)
        return gap, DETOUR * way.sum() / self.arm.transfer_speed + sum(lane.t[-1] + STAND_TIME for lane in plan.lanes)

    def wipe(self):
        """The confirmed plan: transfers and lanes, then home."""
        plan, force_known, lane = self.plan, True, None
        contact = plan.press_depth >= 0
        measure = self.stops_at_corners(plan)

        def on_state(state, detail=""):                     # called by the executor before every motion
            nonlocal force_known, lane
            if state == LANE:                               # the arm stands at the approach pose
                lane = detail
                if lane in measure:
                    self.stand_to_measure("TOP " + measure[lane], plan)
                if force_known:
                    self.set_state(TRANSFER, f"zeroing the force, {BY_ITSELF}")
                    force_known = self.zero_force(contact)
            elif lane in measure:                           # at the retract pose of the lane before
                self.stand_to_measure("BOTTOM " + measure[lane], plan)
                lane = None
            self.set_state(state, f"{detail}, {plan.lanes[detail].name}" if state == LANE else detail)
        self.arm.back_off()                                 # as in search()
        self.set_state(TRANSFER, f"zeroing the force, {BY_ITSELF}")
        force_known = self.zero_force(contact)
        self.arm.run_plan(plan, on_state)
        self.arm.move_to(self.home_q, on_state)
        self.set_state(DONE)

    def stops_at_corners(self, plan):
        """{lane: side} where the arm stops to be measured: the first and the last lane of a dry run with stop_at_corners."""
        if plan.press_depth >= 0 or not self.get_parameter("stop_at_corners").value:
            return {}
        last = len(plan.lanes) - 1
        return {0: "LEFT", last: "RIGHT"} if last else {0: "MIDDLE"}

    def stand_to_measure(self, corner, plan):
        """The arm stands in a corner of the surface until the operator calls START_SERVICE: somebody has a hand between the blade
        and the glass, so nothing here may let the arm move on by itself. ArmError after a stop or a reset, if the arm does not
        stand still, or if nobody knows where it is."""
        stood = self.arm.current_q()
        distance = f"BOTH ENDS of the rubber edge should be {1000 * self.arm.gap():.0f} mm in front of the {plan.window.kind}"
        self.set_state(MEASURE, f"{corner} corner seen from the robot, {distance}. The arm does NOT move before {START_SERVICE} is "
                                "called. EVERYBODY TAKES THEIR HANDS AWAY before that call")
        while self.state == MEASURE:
            if np.abs(self.arm.current_q() - stood).max() > MOVED:
                raise ArmError("the arm moved while it had to stand still")
            time.sleep(0.02)
        if self.state != TRANSFER:                          # only on_start leads there
            raise ArmError(self.detail)


# ---------------------------------------------------------------------------------------------------- the plan for people

def describe_plan(plan, gap, seconds, corners=0):
    """The plan in plain words, for the operator who decides about it. gap: smallest distance of the transfers [m]; corners:
    number of times the arm stops to be measured."""
    w, depth = plan.window, 1000 * plan.press_depth
    touch = ((f"the blade will TOUCH the {w.kind}: pressed {depth:.1f} mm into it" if depth >= 0 else
              f"DRY RUN, no contact: the blade stays {-depth:.0f} mm in front of the {w.kind}")
             + f" in the lanes, at least {1000 * gap:.0f} mm in front of it between them")
    lines = [f"{w.kind.upper()} {w.width:.2f} x {w.height:.2f} m, {-w.position @ w.normal:.2f} m from the arm axis, its centre "
             f"{w.position[2]:+.2f} m from the arm base", touch,
             f"{len(plan.lanes)} lanes, {100 * plan.coverage:.0f} % of the surface, about {max(1, round(seconds / 60))} min",
             *([f"it stops in {corners} corners until {START_SERVICE} is called, to measure the distance to the {w.kind}"] if corners else []),
             *(f"note: {note}" for note in plan.notes),
             f"to START THE ARM call {START_SERVICE}; to drop the plan call {RESET_SERVICE}"]
    return "\n  ".join(["THE PLAN", *lines])


def plan_markers(plan):
    """MarkerArray for RViz: outline of the surface, wiped area and number of every lane; orange = contact, green = dry run."""
    w = plan.window
    x, y, z, a = (float(v) for v in quat_xyzw_from_matrix(w.rotation))
    colour = (1.0, 0.45, 0.0) if plan.press_depth >= 0 else (0.1, 0.8, 0.3)
    markers = [Marker(action=Marker.DELETEALL)]

    def add(kind, scale, alpha, position=(0.0, 0.0, 0.0), **fields):
        m = Marker(type=kind, id=len(markers), scale=Vector3(x=scale[0], y=scale[1], z=scale[2]),
                   color=ColorRGBA(r=colour[0], g=colour[1], b=colour[2], a=alpha), **fields)
        m.header.frame_id = w.frame_id
        m.pose = Pose(position=Point(**dict(zip("xyz", map(float, position), strict=True))), orientation=Quaternion(w=1.0))
        markers.append(m)
        return m
    corners = [Point(**dict(zip("xyz", map(float, c), strict=True))) for c in w.corners()]
    add(Marker.LINE_STRIP, (0.01, 0.0, 0.0), 1.0, points=[*corners, corners[0]])
    for lane in plan.lanes:
        centre = w.to_frame(lane.u, (lane.v_top + lane.v_bottom) / 2)
        area = add(Marker.CUBE, (BLADE_LENGTH - 0.01, lane.v_top - lane.v_bottom, 0.002), 0.4, centre + 0.002 * w.normal)
        area.pose.orientation = Quaternion(x=x, y=y, z=z, w=a)
        add(Marker.TEXT_VIEW_FACING, (0.0, 0.0, 0.08), 1.0, centre + 0.05 * w.normal, text=str(lane.number))
    title = f"{'TOUCH' if plan.press_depth >= 0 else 'dry run'} {1000 * plan.press_depth:+.0f} mm, {100 * plan.coverage:.0f} %"
    add(Marker.TEXT_VIEW_FACING, (0.0, 0.0, 0.06), 1.0, w.to_frame(0.0, w.height / 2 + 0.12), text=title)
    return MarkerArray(markers=markers)


def main():
    rclpy.init()
    node = WipeScenario()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

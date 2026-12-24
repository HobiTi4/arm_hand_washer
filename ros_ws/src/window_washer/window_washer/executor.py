"""ArmExecutor: runs a WipePlan on the arm. Lanes go point by point to the trajectory controller, the transfers between them
are planned by MoveIt with the window in the scene and go to the same controller.

    arm = ArmExecutor(node)              # the node must be spun by ANOTHER thread: the calls below block
    arm.wait_ready()                     # again after every new /window
    arm.run_plan(plan, on_state)         # or arm.move_to(q), arm.run_lane(lane)

Safety rules:
- A message on STOP_TOPIC, stop() or any failure of a motion cancels every goal of the controller at once (also goals
  other nodes sent, e.g. RViz). The controller then holds the position; nothing moves away or tries again by itself.
- After that every motion raises ArmError until reset(), which only the operator's RESET_SERVICE may call.
- All this works only while this process lives. If it dies, the controller finishes the trajectory it has, unless
  safety_monitor cancels it. Neither replaces the emergency stop.
"""
from contextlib import contextmanager
from dataclasses import replace
import os
import threading
import time

import numpy as np
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (Constraints, JointConstraint, MoveItErrorCodes, PlanningScene, PlanningSceneComponents,
                             RobotState)
from moveit_msgs.srv import GetPlanningScene, GetStateValidity
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.contact_force import JOINTS
from window_washer.kinematics import ArmKinematics
from window_washer.safety import (CLEARANCE, SafetyModel, blade_depth, check_plan, check_retreat, check_transfer,
                                  lane_velocities)
from window_washer.safety_monitor import read_limits
from window_washer.scene_objects import Box, floor_box, load_kinds, stand_box, window_boxes
from window_washer.scene_objects_node import collision_object
from window_washer.simple_paths import straight_back
from window_washer.stall_guard import goal_tolerances
from window_washer.strokes import BLADE_LENGTH
from window_washer.topics import BY_ITSELF, JOINT_STATES_TOPIC, LANE, STOP_TOPIC, TRAJECTORY_ACTION, TRANSFER
from window_washer.window import matrix_from_quat_xyzw
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg

GROUP = "xarm7"                  # MoveIt planning group
STALE_AFTER = 0.3                # [s] joint states older than this: the arm's position is unknown
LATE, EXCUSE = 0.1, 0.15         # [s] a loop of 0.02 s that took LATE: this process was stalled, see _run
AT_POSE = 0.005                  # [rad] per joint: the arm stands at a path's first point
JOINT_SPEED_SCALE = 0.1          # share of the joint speed limits (2.14 rad/s) in transfers, on top of transfer_speed
OFF_SURFACE = CLEARANCE + 0.002  # [m] in front of the surface: closer no transfer is planned. The check allows PLAN_MARGIN less
PLAN_MARGIN = OFF_SURFACE - CLEARANCE
AIR = 0.005                      # [m] a transfer may come closer to the surface than its start and its end by this
OFF_FRAME = 0.01                 # [m] of air to the frame, sill and wall in transfers: the camera does not see them better
NEAR = 0.04                      # [m] a blade closer to the surface than this has to back_off() ...
BACK = (0.05, 0.02)              # [m] ... until it is this far off it: the short way if the long one is not free (1 of 8 poses at 0.75 m)
PLANNING_TIME = 2.0              # [s] at most per plan; ~0.2 s is usual
# MoveIt plans at random: some plans fail its own final check, others make large detours. So while the arm stands: plan
# until GOOD_PLANS have passed all checks, but at most PLANS times, and take the fastest.
GOOD_PLANS, PLANS = 4, 16
_ERROR_NAMES = {v: n for n in dir(MoveItErrorCodes) if n.isupper() and isinstance(v := getattr(MoveItErrorCodes, n), int)}
_NO_ANSWER = "the controller has not answered the last goal, the arm may still start: press the emergency stop"


class ArmError(RuntimeError):
    """A motion was refused or ended early; the message is the reason, written for the operator."""


class MotionCancelled(ArmError):
    """Another node cancelled the motion, and its reason has not come on STOP_TOPIC yet."""


class ArmExecutor:
    def __init__(self, node):
        self.node = node
        share = get_package_share_directory("window_washer_description")
        self._limits = read_limits(node)                   # ValueError without config/poc.yaml
        self.transfer_speed = _parameter(node, "transfer_speed", 0.04)
        self._max_arm_speed = _parameter(node, "max_arm_speed", 0.05)
        if not self._max_arm_speed > 0:
            raise ValueError(f"max_arm_speed must be > 0, not {self._max_arm_speed}")
        if not 0 < self.transfer_speed <= self._limits.max_tcp_speed:
            raise ValueError(f"transfer_speed {self.transfer_speed} must be > 0 and <= max_tcp_speed {self._limits.max_tcp_speed}")
        # what the scene_objects node puts into MoveIt's scene: the same files as for that node
        config = os.path.join(share, "config")
        self._surroundings, self._stand_size = load_kinds(
            config, _parameter(node, "scene_file", os.path.join(config, "scene_sim.yaml")))
        model = os.path.join(share, "mjcf", "xarm7_tool.xml")
        self._kin, self._ik = SafetyModel(model), ArmKinematics(model)           # checks; back_off
        self._max_lag = _parameter(node, "max_lag", 0.15)
        self._stopped = None                               # reason of the stop; None = motions are allowed
        self._stops = 0                                    # number of calls of stop() so far, see reset()
        self._stop_lock = threading.Lock()                 # of the two above
        self._sent = None                                  # future: the controller's answer to the last goal
        self._joints = (float("-inf"), None)               # (time of arrival, q)
        self._controller_seen = float("-inf")              # time of the controller's last state message
        self._window = None
        self._scene_checked = float("-inf")                # time of the last _check_scene that found everything
        self._busy = threading.RLock()                     # held during a motion or a whole plan
        group = ReentrantCallbackGroup()                   # answers arrive even while a callback of the node blocks here
        node.create_subscription(JointState, JOINT_STATES_TOPIC, self._on_joint_states, qos_profile_sensor_data,
                                 callback_group=group)
        node.create_subscription(JointTrajectoryControllerState, TRAJECTORY_ACTION.rsplit("/", 1)[0] + "/controller_state",
                                 self._on_controller_state, qos_profile_sensor_data, callback_group=group, raw=True)
        node.create_subscription(WindowMsg, WINDOW_TOPIC, self._on_window, WINDOW_QOS, callback_group=group)
        node.create_subscription(String, STOP_TOPIC, lambda m: self.stop(m.data), 10, callback_group=group)
        self._validity = node.create_client(GetStateValidity, "/check_state_validity", callback_group=group)
        self._scene = node.create_client(GetPlanningScene, "/get_planning_scene", callback_group=group)
        self._move_group = ActionClient(node, MoveGroup, "/move_action", callback_group=group)
        self._action = ActionClient(node, FollowJointTrajectory, TRAJECTORY_ACTION, callback_group=group)
        self._cancel = node.create_client(CancelGoal, TRAJECTORY_ACTION + "/_action/cancel_goal", callback_group=group)

    # --- state

    def wait_ready(self, timeout=60.0, need_window=True):
        """Wait for the arm, MoveIt and the window in MoveIt's scene; ArmError says what is missing after `timeout`.
        need_window=False, here and in are_valid: no window is known yet, the stand and the floor are enough."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                for name, ready in (("MoveIt", self._validity.service_is_ready() and self._scene.service_is_ready()
                                     and self._move_group.server_is_ready()),
                                    (TRAJECTORY_ACTION, self._action.server_is_ready())):
                    if not ready:
                        raise ArmError(f"{name} is not running")
                self.current_q()
                self._check_controller()
                self._check_scene(need_window)
                return
            except ArmError as e:
                if time.monotonic() > deadline:
                    raise ArmError(f"not ready after {timeout:g} s: {e}") from e
            time.sleep(0.2)

    def current_q(self):
        """Measured joint1..joint7 [rad]; ArmError if the last joint state is older than STALE_AFTER."""
        stamp, q = self._joints
        age = time.monotonic() - stamp
        if age > STALE_AFTER:
            raise ArmError("no joint states" + (f" for {age:.2f} s" if q is not None else " received yet"))
        return q

    def is_valid(self, q):
        """MoveIt's verdict on the arm at q: within the joint limits, no collision with itself or the scene. ArmError if
        the scene does not hold the current window (checked at most once a second)."""
        return self.are_valid([q])[0]

    def are_valid(self, qs, need_window=True):
        """is_valid for many poses (n, 7), a few requests at a time: faster than one by one."""
        if time.monotonic() - self._scene_checked > 1.0:
            self._check_scene(need_window)
        valid = []
        for i in range(0, len(qs), 8):                     # a ROS service queues 10 requests and drops the rest
            futures = [self._validity.call_async(GetStateValidity.Request(robot_state=_robot_state(q), group_name=GROUP))
                       for q in qs[i:i + 8]]
            valid += [_wait(f, 10.0, "MoveIt state validity").valid for f in futures]
        return valid

    def gap(self):
        """Distance [m] of the blade in front of the current surface, negative behind it; inf if there is no window."""
        window, (tcp, blade, _) = self._window, self._kin.fk(self.current_q())
        return np.inf if window is None else -blade_depth(window, tcp, blade)

    def transfer_gap(self, start, goal):
        """Distance [m] in front of the surface that every part of the arm and the tool keeps in a transfer between these joints:
        about that of its ends, so that a dry run is as far away between the lanes as in them."""
        tcp, blade, _ = self._kin.path([start, goal])
        return max(CLEARANCE, -blade_depth(self._window, tcp, blade).max() - AIR - PLAN_MARGIN)

    # --- motion

    def back_off(self):
        """The first motion after a stop with the blade on or near the surface: slowly straight back along its normal. Does
        nothing if the blade is NEAR or more in front of it."""
        with self._motion():
            gap, window, why = self.gap(), self._window, ""
            if gap >= NEAR:
                return
            for back in BACK:
                if gap > back - 0.002:
                    return                                 # the long way is not free, but a transfer may start here
                try:
                    t, q = straight_back(window, self.current_q(), self._ik, back - gap)
                    why = "; ".join(check_retreat(t, q, window, self._limits, self._kin))
                except ValueError as e:
                    why = str(e)
                if not why and not all(self.are_valid([*q[::5], q[-1]])):
                    why = "MoveIt sees a collision or a joint limit"
                if not why:
                    return self.run_path(t, q, "way back from the surface")
            raise ArmError(f"the blade is {1000 * gap:.0f} mm in front of the surface and the arm cannot go straight back "
                           f"({why}): move it by hand, best to home_q")

    def move_to(self, q, on_state=lambda state, detail="": None):
        """Transfer to q: planned by MoveIt around the scene. The TCP is never faster than the parameter transfer_speed, no
        part of the arm and the tool faster than max_arm_speed.
        on_state is called with TRANSFER twice: with a detail while the arm stands and MoveIt plans, without one when it moves.
        Refused if the start or the end does not pass safety.check_transfer, e.g. with the blade on the surface."""
        with self._motion():
            on_state(TRANSFER, f"planning, {BY_ITSELF}")
            now, q = self.current_q(), np.asarray(q, float)
            self._check_scene()
            for name, pose in (("start", now), ("end", q)):
                problems = self._problems([0.0, 1.0], [pose, pose], np.zeros((2, 7)))
                if problems:
                    raise ArmError(f"transfer refused, at its {name}: {problems}")
                if not self.is_valid(pose):
                    raise ArmError(f"transfer refused: MoveIt rejects its {name} pose (collision or joint limit)")
            if np.abs(q - now).max() > 1e-3:
                trajectory = self._plan_transfer(now, q)
                on_state(TRANSFER)
                self._run(trajectory, "transfer")

    def run_lane(self, lane):
        """Run a wipe_plan.LanePath as it is. The arm must stand at lane.q[0]."""
        self.run_path(lane.t, lane.q, lane.name)

    def run_path(self, t, q, what):
        """Run a timed joint path (n,), (n, 7) as it is: the same points at the same times. It is NOT checked here: whoever
        made it has asked safety.py and are_valid.

        The points also get the velocities of the path. Without them the controller moves in straight pieces with a jerk at
        every point, which shows up as force peaks of ~100 N in the estimate from the joint torques.
        """
        with self._motion():
            points = [JointTrajectoryPoint(positions=qi.tolist(), velocities=v.tolist(),
                                           time_from_start=Duration(seconds=float(ti)).to_msg())
                      for ti, qi, v in zip(t, q, lane_velocities(t, q), strict=True)]
            self._run(JointTrajectory(joint_names=JOINTS, points=points), what)

    def run_plan(self, plan, on_state=lambda state, detail="": None):
        """All lanes of a wipe_plan.WipePlan, each after a transfer to its start. Ends at the last lane's retract pose.
        Refused if safety.check_plan finds a problem or the plan is for another window than /window.
        on_state has the arguments of topics.format_state: TRANSFER when the lane before is finished, see move_to, and
        (LANE, index) when the arm stands at the lane's start."""
        with self._motion():
            self._check_scene()
            self._check_window(plan.window, 0.001)
            problems = check_plan(plan, self._limits, self._kin)
            if problems:
                raise ArmError(f"the plan is not safe: {'; '.join(problems)}")
            for i, lane in enumerate(plan.lanes):
                self.move_to(lane.q[0], on_state)
                self._check_window(plan.window, self._limits.max_window_jump)
                on_state(LANE, i)
                self.run_lane(lane)

    def stop(self, reason):
        """Stop the arm now and refuse every motion until reset(). Callable from any thread, any number of times."""
        with self._stop_lock:
            self._stops += 1
            self._halt(reason)

    def reset(self):
        """Allow motions again after a stop. Only for the operator's RESET_SERVICE. Waits until the stopped motion has
        returned. ArmError, and the stop stays, if the arm could still move or somebody stops again meanwhile."""
        stops = self._stops
        with self._busy:
            if self._sent is not None and not self._sent.done():
                raise ArmError(f"NOT reset: {_NO_ANSWER}")
            # answered after the stop's own cancel requests, so none of them can still hit the next motion
            _wait(self._cancel.call_async(CancelGoal.Request()), 2.0, "NOT reset: controller")
            with self._stop_lock:
                if self._stops != stops:
                    raise ArmError(f"NOT reset: stopped again during the reset ({self._stopped})")
                self._stopped = None

    # --- internals

    def _halt(self, reason):
        """What stop() does. A motion that fails calls this one: it is no new stop for a reset() that waits for its end."""
        if self._stopped is None:
            self._stopped = reason or "no reason given"
            self.node.get_logger().error(f"STOP: {self._stopped}")
        self._cancel.call_async(CancelGoal.Request())      # zero goal id and time = every goal of the controller

    def _on_joint_states(self, msg):
        position = dict(zip(msg.name, msg.position, strict=False))
        if all(j in position for j in JOINTS):
            self._joints = (time.monotonic(), np.array([position[j] for j in JOINTS]))

    def _on_controller_state(self, _):
        self._controller_seen = time.monotonic()

    def _check_controller(self):
        """The controller publishes its state only while it is active. One that is still starting accepts a goal, too, and
        then replaces it by "hold"."""
        if time.monotonic() - self._controller_seen > 1.0:
            raise ArmError("the trajectory controller is not active")

    def _on_window(self, msg):
        try:
            self._window = from_msg(msg)
        except ValueError as e:
            self._window = None
            self.node.get_logger().error(f"window ignored: {e}")
        self._scene_checked = float("-inf")

    @contextmanager
    def _motion(self):
        """One motion at a time, none after a stop; whatever goes wrong inside stops the arm."""
        if not self._busy.acquire(blocking=False):
            raise ArmError("refused: another motion is running")
        try:
            self._check_not_stopped("refused")
            yield
        except BaseException as e:
            self._halt(str(e) or type(e).__name__)
            raise
        finally:
            self._busy.release()

    def _check_not_stopped(self, what):
        if self._stopped is not None:
            raise ArmError(f"{what}: stopped ({self._stopped})")

    def _check_window(self, window, limit):
        """The plan's window must still be the current one, every corner within `limit` [m]."""
        now = self._window
        if now is None or now.kind != window.kind:
            raise ArmError(f"the plan's {window.kind} is not on {WINDOW_TOPIC} any more")
        off = np.linalg.norm(now.corners() - window.corners(), axis=1).max()
        if not off <= limit:
            raise ArmError(f"the plan was made for another window: {WINDOW_TOPIC} is {off * 1000:.0f} mm away from it")

    def _check_scene(self, need_window=True):
        """MoveIt's scene must hold the stand, the floor and everything around the current window, each corner within 1 mm,
        and nothing of another window. Otherwise nothing may be planned or validated: the arm would go through what is
        missing."""
        window = self._window
        if window is None and not need_window:
            boxes = []
        elif window is None or window.frame_id != "link_base" or window.kind not in self._surroundings:
            raise ArmError(f"no window or board in link_base on {WINDOW_TOPIC}")
        else:
            boxes = window_boxes(window, **self._surroundings[window.kind])
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        scene = _wait(self._scene.call_async(request), 5.0, "MoveIt planning scene").scene
        objects = {o.id: _corners(o) for o in scene.world.collision_objects if o.primitives}
        for name in objects:
            if name.startswith("window_") and name not in {b.name for b in boxes}:
                raise ArmError(f"MoveIt's scene still has {name} of another window")
        for box in [stand_box(self._stand_size), floor_box(self._stand_size), *boxes]:
            if box.name not in objects:
                raise ArmError(f"{box.name} is not in MoveIt's scene (is scene_objects running?)")
            off = np.linalg.norm(objects[box.name] - box.corners(), axis=1).max()
            if not off < 0.001:
                raise ArmError(f"{box.name} is {off * 1000:.0f} mm off in MoveIt's scene: not the current window, or "
                               "scene_objects has another scene_file")
        if window is not None and window is self._window:
            self._scene_checked = time.monotonic()

    def _problems(self, t, q, qd, gap=CLEARANCE):
        """Why safety refuses this transfer, "" if it does not. gap: see transfer_gap."""
        return "; ".join(check_transfer(t, q, qd, self._window, self._limits, self._kin, gap))

    def _plan_transfer(self, start, goal):
        """Collision-free timed trajectory from MoveIt, slowed down. The arm does not move here.

        For this plan only the scene has more: a slab transfer_gap in front of the surface's plane and 1 m wider on every
        side, because the blade may touch the glass in MoveIt's scene (for the lanes), but never during a transfer; and
        everything around the glass is OFF_FRAME larger on every side.
        """
        w, thick, gap = self._window, 0.1, self.transfer_gap(start, goal)
        slab = Box("transfer_keep_out", np.array([w.width + 2, w.height + 2, thick]),
                   w.position + (gap + PLAN_MARGIN - thick / 2) * w.normal, w.rotation, w.frame_id)
        grown = [replace(b, size=b.size + 2 * OFF_FRAME) for b in window_boxes(w, **self._surroundings[w.kind])
                 if not b.name.startswith("window_glass")]
        request = MoveGroup.Goal()
        request.planning_options.plan_only = True          # MoveIt never moves the arm itself
        request.planning_options.planning_scene_diff = PlanningScene(is_diff=True, robot_state=RobotState(is_diff=True))
        request.planning_options.planning_scene_diff.world.collision_objects = [collision_object(b) for b in (slab, *grown)]
        r = request.request
        r.group_name, r.start_state = GROUP, _robot_state(start)
        r.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=j, position=float(x), tolerance_above=1e-4, tolerance_below=1e-4, weight=1.0)
            for j, x in zip(JOINTS, goal, strict=True)])]
        r.max_velocity_scaling_factor = r.max_acceleration_scaling_factor = JOINT_SPEED_SCALE
        r.allowed_planning_time, r.num_planning_attempts = PLANNING_TIME, 4      # MoveIt combines 4 into a shorter one
        good, why = [], ""
        for _ in range(PLANS):
            self._check_not_stopped("transfer")            # a stop ends the planning, reset() waits for that
            handle = _wait(self._move_group.send_goal_async(request), 5.0, "MoveIt planning")
            if not handle.accepted:
                raise ArmError("MoveIt rejected the planning request")
            result = _wait(handle.get_result_async(), PLANNING_TIME + 5.0, "MoveIt planning").result
            trajectory = result.planned_trajectory.joint_trajectory
            if result.error_code.val != MoveItErrorCodes.SUCCESS:
                why = why or f"MoveIt says {_ERROR_NAMES.get(result.error_code.val, result.error_code.val)}"
                continue
            self._slow_down(trajectory)
            problems = self._problems([_seconds(p.time_from_start) for p in trajectory.points],
                                      [p.positions for p in trajectory.points], [p.velocities for p in trajectory.points], gap)
            if problems:
                why = problems
                continue
            good.append(trajectory)
            if len(good) == GOOD_PLANS:
                break
        if not good:
            raise ArmError(f"no transfer found in {PLANS} plans, for example: {why} (is the start or the end too "
                           "close to the surface, its frame or the stand?)")
        return min(good, key=_duration)                    # the fastest one: the TCP has the shortest way

    def _slow_down(self, trajectory):
        """In place: the same path with the time stretched wherever the TCP would be faster than transfer_speed or any part of
        the arm and the tool faster than max_arm_speed. The controller plays a cubic through positions and velocities, so
        the velocities shrink by the same factor. No accelerations: with them it would play a quintic."""
        stretch = []
        for p in trajectory.points:
            tcp, arm = self._speeds(np.array(p.positions), np.array(p.velocities))
            stretch.append(max(1.0, tcp / (0.95 * self.transfer_speed), arm / (0.95 * self._max_arm_speed)))
            # 0.95: 5 % for the curve between the points
        times = [_seconds(p.time_from_start) for p in trajectory.points]
        t = 0.0
        for i, p in enumerate(trajectory.points):
            if i:
                t += (times[i] - times[i - 1]) * max(stretch[i - 1], stretch[i])
            p.time_from_start = Duration(seconds=t).to_msg()
            p.velocities, p.accelerations = [v / stretch[i] for v in p.velocities], []

    def _speeds(self, q, qd):
        """Speed [m/s] of the TCP and of the fastest part (joint centres, corners of tool and camera, ends of the blade)."""
        h = 1e-4
        tcp, blade, points = (b - a for a, b in zip(self._kin.fk(q), self._kin.fk(q + h * qd), strict=True))
        parts = np.vstack([points, tcp + BLADE_LENGTH / 2 * blade, tcp - BLADE_LENGTH / 2 * blade])
        return np.linalg.norm(tcp) / h, np.linalg.norm(parts, axis=1).max() / h

    def _run(self, trajectory, what):
        """Send a trajectory that starts where the arm stands and wait for its end."""
        self._check_not_stopped(what)                      # a stop may have come while MoveIt was planning
        self._check_controller()
        off = np.abs(self.current_q() - trajectory.points[0].positions).max()
        if not off <= AT_POSE:
            raise ArmError(f"{what} refused: the arm is {off:.3f} rad away from its first point")
        # with these tolerances the controller aborts after a freeze of the computer, instead of catching up with a jump;
        # header.stamp stays 0: the motion starts now, no wall clock involved
        tolerances = goal_tolerances(np.array([_seconds(p.time_from_start) for p in trajectory.points]),
                                     np.array([p.positions for p in trajectory.points]), self._max_lag)
        goal = FollowJointTrajectory.Goal(trajectory=trajectory, **tolerances)
        self._sent = accepted = self._action.send_goal_async(goal)
        # A stop that overtook the goal on its way found nothing to cancel, and a controller that was frozen accepts it even
        # after the timeout below, when nobody waits any more: cancel again.
        accepted.add_done_callback(lambda _: self._stopped is not None and self._halt(self._stopped))
        try:
            handle = _wait(accepted, 2.0, "")
        except ArmError as e:
            raise ArmError(f"{what}: {_NO_ANSWER}") from e
        if not handle.accepted:
            raise ArmError(f"{what}: rejected by the controller")
        done, result = threading.Event(), handle.get_result_async()
        result.add_done_callback(lambda _: done.set())
        tick, heard, excused_until = time.monotonic(), 0.0, None
        deadline = tick + _duration(trajectory) + 3.0
        try:
            while not done.wait(0.02):
                self._check_not_stopped(what)
                # If this loop is late the computer did not run this process, and the joint states are waiting: they get
                # EXCUSE to come in. Once until a new one has come, so a slow computer never hides an arm that is silent.
                now = time.monotonic()
                if self._joints[0] != heard:
                    heard, excused_until = self._joints[0], None
                if now - tick > LATE and excused_until is None:
                    excused_until = now + EXCUSE
                tick = now
                if excused_until is None or now > excused_until:
                    self.current_q()
                if time.monotonic() > deadline:
                    raise ArmError(f"{what}: not finished 3 s after its planned end")
            self._check_not_stopped(what)
        except BaseException as e:
            self._halt(str(e) or type(e).__name__)
            if not done.wait(1.0):
                raise ArmError(f"{e}; the controller did NOT confirm the stop: press the emergency stop") from e
            raise
        response = result.result()
        if response.status == GoalStatus.STATUS_CANCELED:  # by safety_monitor; its reason may still be on the way
            time.sleep(0.2)
            self._check_not_stopped(what)
            raise MotionCancelled(f"{what}: cancelled by another node")
        if response.result.error_code in (FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED,
                                          FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED):
            raise ArmError(f"{what}: the arm fell behind its path: the computer froze for a moment, or the arm is blocked or "
                           f"lags ({response.result.error_string})")
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            raise ArmError(f"{what}: ended by the controller (status {response.status}, error "
                           f"{response.result.error_code} {response.result.error_string})")


def _wait(future, timeout, what):
    """Result of a future completed by the thread that spins the node."""
    done = threading.Event()
    future.add_done_callback(lambda _: done.set())
    if not done.wait(timeout):
        raise ArmError(f"{what}: no answer within {timeout:g} s")
    return future.result()


def _robot_state(q):
    """Arm at q, everything else as in MoveIt's scene."""
    return RobotState(joint_state=JointState(name=JOINTS, position=[float(x) for x in q]), is_diff=True)


def _seconds(duration_msg):
    return duration_msg.sec + duration_msg.nanosec * 1e-9


def _duration(trajectory):
    return _seconds(trajectory.points[-1].time_from_start)


def _corners(obj):
    """(8, 3) corners of a one-box moveit_msgs/CollisionObject, ordered as scene_objects.Box.corners."""
    p, R = np.zeros(3), np.eye(3)
    for pose in (obj.pose, obj.primitive_poses[0]):        # the object's pose, then the box in it
        a, o = pose.position, pose.orientation
        p, R = p + R @ [a.x, a.y, a.z], R @ matrix_from_quat_xyzw([o.x, o.y, o.z, o.w])
    return Box(obj.id, np.array(obj.primitives[0].dimensions), p, R, "").corners()


def _parameter(node, name, default):
    """Value of a parameter the node may have declared already."""
    return (node.get_parameter(name) if node.has_parameter(name) else node.declare_parameter(name, default)).value

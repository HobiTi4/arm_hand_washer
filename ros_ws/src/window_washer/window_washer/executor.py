"""ArmExecutor: runs a WipePlan on the arm. Lanes go unchanged to the trajectory controller, the transfers between them
are planned by MoveIt with the window in the scene and go to the same controller.

    arm = ArmExecutor(node)              # the node must be spun by ANOTHER thread: the calls below block
    arm.wait_ready()
    arm.run_plan(plan)                   # or arm.move_to(q), arm.run_lane(lane)

Safety rules:
- A message on STOP_TOPIC, stop() or any failure of a motion cancels every goal of the controller at once (also goals
  other nodes sent, e.g. RViz). The controller then holds the position; nothing moves away or tries again by itself.
- After that every motion raises ArmError until reset() is called.
- It works only while this process lives: if it dies, the controller finishes the trajectory it has. It does not replace
  the emergency stop.
"""
from contextlib import contextmanager
import os
import threading
import time

import numpy as np
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTolerance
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

from window_washer.contact_force import JOINTS, ArmModel
from window_washer.scene_objects import Box
from window_washer.scene_objects_node import collision_object
from window_washer.strokes import BLADE_LENGTH
from window_washer.topics import JOINT_STATES_TOPIC, STOP_TOPIC, TRAJECTORY_ACTION
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg

GROUP = "xarm7"                  # MoveIt planning group
STALE_AFTER = 0.3                # [s] joint states older than this: the arm's position is unknown
AT_POSE = 0.005                  # [rad] per joint: the arm stands at a path's first point
PATH_TOLERANCE = 0.1             # [rad] per joint: the controller aborts if the arm is that far from the path (blocked)
GOAL_TOLERANCE = 0.01            # [rad] per joint at the end of a path
OFF_SURFACE = 0.01               # [m] a transfer keeps the tool at least this far in front of the surface
PLANNING_TIME = 5.0              # [s] per attempt
PLAN_ATTEMPTS = 5                # MoveIt plans at random and some plans fail its own final check; the arm stands still


class ArmError(RuntimeError):
    """A motion was refused or ended early; the message is the reason, written for the operator."""


class ArmExecutor:
    def __init__(self, node):
        self.node = node
        self.speed_scale = float(node.declare_parameter("transfer_speed_scale", 0.10).value)
        if not 0 < self.speed_scale <= 1:                  # MoveIt silently turns values outside into full speed
            raise ValueError(f"transfer_speed_scale must be in (0, 1], not {self.speed_scale}")
        share = get_package_share_directory("window_washer_description")
        self._model = ArmModel(os.path.join(share, "mjcf", "xarm7_tool.xml"))      # world = link_base
        self._stopped = None                               # reason of the stop; None = motions are allowed
        self._joints = (float("-inf"), None)               # (time of arrival, q)
        self._window = None
        self._busy = threading.RLock()                     # held during a motion or a whole plan
        group = ReentrantCallbackGroup()                   # answers arrive even while a callback of the node blocks here
        node.create_subscription(JointState, JOINT_STATES_TOPIC, self._on_joint_states, qos_profile_sensor_data,
                                 callback_group=group)
        node.create_subscription(WindowMsg, WINDOW_TOPIC, self._on_window, WINDOW_QOS, callback_group=group)
        node.create_subscription(String, STOP_TOPIC, lambda m: self.stop(m.data), 10, callback_group=group)
        self._validity = node.create_client(GetStateValidity, "/check_state_validity", callback_group=group)
        self._scene = node.create_client(GetPlanningScene, "/get_planning_scene", callback_group=group)
        self._move_group = ActionClient(node, MoveGroup, "/move_action", callback_group=group)
        self._action = ActionClient(node, FollowJointTrajectory, TRAJECTORY_ACTION, callback_group=group)
        self._cancel = node.create_client(CancelGoal, TRAJECTORY_ACTION + "/_action/cancel_goal", callback_group=group)

    # --- state

    def wait_ready(self, timeout=60.0):
        """Wait for the arm, MoveIt and the window in MoveIt's scene; ArmError says what is missing after `timeout`."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                for name, ready in (("MoveIt", self._validity.service_is_ready() and self._scene.service_is_ready()
                                     and self._move_group.server_is_ready()),
                                    (TRAJECTORY_ACTION, self._action.server_is_ready())):
                    if not ready:
                        raise ArmError(f"{name} is not running")
                self.current_q()
                self._check_scene()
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
        """MoveIt's verdict on the arm at q: within the joint limits, no collision with itself or the scene."""
        return self.are_valid([q])[0]

    def are_valid(self, qs):
        """is_valid for many poses (n, 7), a few requests at a time: faster than one by one."""
        valid = []
        for i in range(0, len(qs), 8):                     # a ROS service queues 10 requests and drops the rest
            futures = [self._validity.call_async(GetStateValidity.Request(robot_state=_robot_state(q), group_name=GROUP))
                       for q in qs[i:i + 8]]
            valid += [_wait(f, 10.0, "MoveIt state validity").valid for f in futures]
        return valid

    # --- motion

    def move_to(self, q):
        """Transfer to q: planned by MoveIt around the scene, at `transfer_speed_scale` of the joint speed limits.
        Refused if the blade is less than OFF_SURFACE in front of the surface at the start or at the end."""
        with self._motion():
            now, q = self.current_q(), np.asarray(q, float)
            self._check_scene()
            for name, pose in (("start", now), ("end", q)):
                gap = self._blade_gap([pose])
                if not gap >= OFF_SURFACE:
                    raise ArmError(f"transfer refused: at its {name} the blade is {gap * 1000:.0f} mm in front of the "
                                   f"surface, less than {OFF_SURFACE * 1000:.0f} mm")
                if not self.is_valid(pose):
                    raise ArmError(f"transfer refused: MoveIt rejects its {name} pose (collision or joint limit)")
            if np.abs(q - now).max() > 1e-3:
                self._run(self._plan_transfer(now, q), "transfer")

    def run_lane(self, lane):
        """Run a wipe_plan.LanePath as it is: the same points at the same times. The arm must stand at lane.q[0]."""
        with self._motion():
            points = [JointTrajectoryPoint(positions=q.tolist(), time_from_start=Duration(seconds=float(t)).to_msg())
                      for t, q in zip(lane.t, lane.q, strict=True)]
            self._run(JointTrajectory(joint_names=JOINTS, points=points), f"lane u={lane.u:+.3f}")

    def run_plan(self, plan):
        """All lanes of a wipe_plan.WipePlan, each after a transfer to its start. Ends at the last lane's retract pose."""
        with self._motion():
            for i, lane in enumerate(plan.lanes, 1):
                self.node.get_logger().info(f"lane {i}/{len(plan.lanes)}: transfer, then u={lane.u:+.3f} m")
                self.move_to(lane.q[0])
                self.run_lane(lane)

    def stop(self, reason):
        """Stop the arm now and refuse every motion until reset(). Callable from any thread, any number of times."""
        if self._stopped is None:
            self._stopped = reason or "no reason given"
            self.node.get_logger().error(f"STOP: {self._stopped}")
        self._cancel.call_async(CancelGoal.Request())      # zero goal id and time = every goal of the controller

    def reset(self):
        """Allow motions again after a stop; the operator decides that. Waits until the stopped motion has returned."""
        with self._busy:
            # answered after the stop's own cancel requests, so none of them can still hit the next motion
            _wait(self._cancel.call_async(CancelGoal.Request()), 2.0, "reset: controller")
            self._stopped = None

    # --- internals

    def _on_joint_states(self, msg):
        position = dict(zip(msg.name, msg.position, strict=False))
        if all(j in position for j in JOINTS):
            self._joints = (time.monotonic(), np.array([position[j] for j in JOINTS]))

    def _on_window(self, msg):
        self._window = from_msg(msg)

    @contextmanager
    def _motion(self):
        """One motion at a time, none after a stop; whatever goes wrong inside stops the arm."""
        if not self._busy.acquire(blocking=False):
            raise ArmError("refused: another motion is running")
        try:
            self._check_not_stopped("refused")
            yield
        except BaseException as e:
            self.stop(str(e) or type(e).__name__)
            raise
        finally:
            self._busy.release()

    def _check_not_stopped(self, what):
        if self._stopped is not None:
            raise ArmError(f"{what}: stopped ({self._stopped})")

    def _check_scene(self):
        """The surroundings of /window must be in MoveIt's scene, otherwise transfers would be planned through them."""
        if self._window is None or self._window.frame_id != "link_base":
            raise ArmError(f"no window in link_base on {WINDOW_TOPIC}")
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        objects = _wait(self._scene.call_async(request), 5.0, "MoveIt planning scene").scene.world.collision_objects
        centres = [[o.pose.position.x, o.pose.position.y, o.pose.position.z] for o in objects]
        if not any(np.linalg.norm(c - self._window.position) < 0.05 for c in centres):
            raise ArmError("the window is not in MoveIt's planning scene (is scene_objects running?)")

    def _blade_gap(self, qs):
        """Smallest distance [m] of the blade's ends in front of the surface's plane over the poses qs; < 0 = behind it."""
        gap = np.inf
        for q in qs:
            self._model.evaluate(q)
            d, site = self._model.d, self._model.site
            ends = d.site_xpos[site] + np.outer([-BLADE_LENGTH / 2, BLADE_LENGTH / 2], d.site_xmat[site][[0, 3, 6]])
            gap = min(gap, ((ends - self._window.position) @ self._window.normal).min())
        return gap

    def _plan_transfer(self, start, goal):
        """Collision-free timed trajectory from MoveIt. The arm does not move here.

        For this plan only, a slab OFF_SURFACE in front of the surface's plane and 1 m wider on every side joins the
        scene: the blade may touch the glass in MoveIt's scene (for the lanes), but never during a transfer.
        """
        w, thick = self._window, 0.1
        slab = Box("transfer_keep_out", np.array([w.width + 2, w.height + 2, thick]),
                   w.position + (OFF_SURFACE - thick / 2) * w.normal, w.rotation, w.frame_id)
        request = MoveGroup.Goal()
        request.planning_options.plan_only = True          # MoveIt never moves the arm itself
        request.planning_options.planning_scene_diff = PlanningScene(is_diff=True, robot_state=RobotState(is_diff=True))
        request.planning_options.planning_scene_diff.world.collision_objects = [collision_object(slab)]
        r = request.request
        r.group_name, r.start_state = GROUP, _robot_state(start)
        r.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=j, position=float(x), tolerance_above=1e-4, tolerance_below=1e-4, weight=1.0)
            for j, x in zip(JOINTS, goal, strict=True)])]
        r.max_velocity_scaling_factor = r.max_acceleration_scaling_factor = self.speed_scale
        r.allowed_planning_time, r.num_planning_attempts = PLANNING_TIME, 8      # the best of 8: shorter detours
        for _ in range(PLAN_ATTEMPTS):
            handle = _wait(self._move_group.send_goal_async(request), 5.0, "MoveIt planning")
            if not handle.accepted:
                raise ArmError("MoveIt rejected the planning request")
            result = _wait(handle.get_result_async(), PLANNING_TIME + 5.0, "MoveIt planning").result
            trajectory = result.planned_trajectory.joint_trajectory
            if result.error_code.val != MoveItErrorCodes.SUCCESS:
                why = f"MoveIt error {result.error_code.val} {result.error_code.message}"
            elif self._blade_gap([p.positions for p in trajectory.points]) < OFF_SURFACE / 2:   # MoveIt's word, checked
                why = "MoveIt's path comes too close to the surface"
            else:
                return trajectory
        raise ArmError(f"no transfer found in {PLAN_ATTEMPTS} attempts, the last one: {why}")

    def _run(self, trajectory, what):
        """Send a trajectory that starts where the arm stands and wait for its end."""
        off = np.abs(self.current_q() - trajectory.points[0].positions).max()
        if not off <= AT_POSE:
            raise ArmError(f"{what} refused: the arm is {off:.3f} rad away from its first point")
        tolerances = {f"{kind}_tolerance": [JointTolerance(name=j, position=x) for j in JOINTS]
                      for kind, x in (("path", PATH_TOLERANCE), ("goal", GOAL_TOLERANCE))}
        goal = FollowJointTrajectory.Goal(trajectory=trajectory, goal_time_tolerance=DurationMsg(sec=1), **tolerances)
        duration = Duration.from_msg(trajectory.points[-1].time_from_start).nanoseconds * 1e-9
        accepted = self._action.send_goal_async(goal)
        # a stop that overtook the goal on its way to the controller found nothing to cancel: cancel again
        accepted.add_done_callback(lambda _: self._stopped is not None and self.stop(self._stopped))
        handle = _wait(accepted, 2.0, f"{what}: controller")
        if not handle.accepted:
            raise ArmError(f"{what}: rejected by the controller")
        done, result = threading.Event(), handle.get_result_async()
        result.add_done_callback(lambda _: done.set())
        deadline = time.monotonic() + duration + 3.0
        try:
            while not done.wait(0.02):
                self._check_not_stopped(what)
                self.current_q()
                if time.monotonic() > deadline:
                    raise ArmError(f"{what}: not finished 3 s after its planned end")
            self._check_not_stopped(what)
        except BaseException as e:
            self.stop(str(e) or type(e).__name__)
            if not done.wait(1.0):
                raise ArmError(f"{e}; the controller did NOT confirm the stop: press the emergency stop") from e
            raise
        response = result.result()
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

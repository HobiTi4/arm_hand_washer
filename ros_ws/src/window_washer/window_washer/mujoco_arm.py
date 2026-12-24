"""mujoco_arm: a simulated xArm7 with real contact behind the topics and the action of the real arm.

Loads a scene MJCF (parameter `scene_xml`), runs its physics in real time and offers what ros2_control offers for the
real arm: the FollowJointTrajectory action TRAJECTORY_ACTION and /joint_states (position, velocity, effort, ~100 Hz),
plus FORCE_TRUE_TOPIC, the normal force on the surface. It starts in home_q of config/poc.yaml, so it needs that parameter
file, as every node (mujoco_moveit.launch.py passes it). Goals are accepted, rejected, cancelled and aborted as
joint_trajectory_controller does it; after a cancel or an abort the arm holds its position.
"""
import gc
import os
import sys
import threading
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from window_washer.arm_sim import GOAL_TIME, GOAL_TOLERANCE, GOAL_VIOLATED, PATH_TOLERANCE, PATH_VIOLATED, SUCCEEDED, ArmSim
from window_washer.contact_force import JOINTS
from window_washer.topics import FORCE_TRUE_TOPIC, JOINT_STATES_TOPIC, TRAJECTORY_ACTION

PERIOD = 0.01          # [s] between two /joint_states
MAX_LAG = 0.1          # [s] the physics catches up at most this much; beyond that it runs slower than real time
RESULT_CODES = {SUCCEEDED: FollowJointTrajectory.Result.SUCCESSFUL,
                PATH_VIOLATED: FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED,
                GOAL_VIOLATED: FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED}


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def arrays(traj):
    """(t, q, qd, qdd) of a JointTrajectory in the order of JOINTS; qd, qdd None if no point has them."""
    order = [traj.joint_names.index(j) for j in JOINTS]
    column = lambda f: np.array([getattr(p, f) for p in traj.points], float)[:, order] if getattr(traj.points[0], f) else None
    return np.array([seconds(p.time_from_start) for p in traj.points]), column("positions"), column("velocities"), column("accelerations")


def goal_error(traj, now):
    """Why joint_trajectory_controller rejects this JointTrajectory at time `now` [s], or "" if it is accepted."""
    if sorted(traj.joint_names) != JOINTS:
        return f"joint names are {list(traj.joint_names)}, not joint1..joint7"
    if not traj.points:
        return "empty trajectory"
    for f in ("positions", "velocities", "accelerations"):
        n = {len(getattr(p, f)) for p in traj.points}
        if n != {7} and (f == "positions" or n != {0}):
            return f"every point needs 7 {f}"
    t, q, qd, qdd = arrays(traj)
    if not all(np.isfinite(x).all() for x in (t, q, qd, qdd) if x is not None):
        return "not finite"
    if t[0] < 0 or (np.diff(t) <= 0).any():
        return "time_from_start does not increase"
    if qd is not None and np.abs(qd[-1]).max() > 1e-6:
        return "the velocity of the last point is not zero"
    start = seconds(traj.header.stamp)
    return "it ends in the past" if start and start + t[-1] < now else ""


def tolerances(default, given):
    """Goal tolerances (JointTolerance) over the defaults: 0 keeps the default, negative = no limit."""
    tol = default.copy()
    for g in given:
        if g.name in JOINTS and g.position:
            tol[JOINTS.index(g.name)] = g.position if g.position > 0 else np.inf
    return tol


class MujocoArm(Node):
    def __init__(self):
        super().__init__("mujoco_arm")
        share = get_package_share_directory("window_washer_description")
        scene = self.declare_parameter("scene_xml", os.path.join(share, "mjcf", "scene_window.xml")).value
        self.sim = ArmSim(scene, self.declare_parameter("home_q", Parameter.Type.DOUBLE_ARRAY).value)
        self.lock = threading.Lock()                            # of self.sim: the physics and the goals run in threads
        self.states = self.create_publisher(JointState, JOINT_STATES_TOPIC, 10)
        self.force = self.create_publisher(Float64, FORCE_TRUE_TOPIC, 10)
        # as joint_trajectory_controller: this message says that goals are carried out (only the joint names are filled in)
        self.active = self.create_publisher(JointTrajectoryControllerState, TRAJECTORY_ACTION.rsplit("/", 1)[0] + "/controller_state", 10)
        self.t_done = None                                      # wall time up to which the physics has run
        # steady clock: a timer on the node's clock stalls when the wall clock steps (WSL corrects it by seconds)
        self.create_timer(PERIOD, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.server = ActionServer(self, FollowJointTrajectory, TRAJECTORY_ACTION, self.execute, goal_callback=self.on_goal,
                                   cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=ReentrantCallbackGroup())
        self.get_logger().info(f"simulated arm in {scene}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def tick(self):
        """Run the physics up to the present and publish the state."""
        # the time stamp is the moment up to which the physics runs, not the end of the computation: on a busy computer that
        # takes up to 0.1 s now and then, and the arm would seem to jump between a late stamp and the next one
        now, stamp, dt = time.monotonic(), self.get_clock().now().to_msg(), self.sim.m.opt.timestep
        if self.t_done is None:
            self.t_done = now
        if now - self.t_done > MAX_LAG:
            self.get_logger().warn("the simulation is slower than real time", throttle_duration_sec=5.0)
            self.t_done = now - MAX_LAG
        n = int((now - self.t_done) / dt)
        self.t_done += n * dt
        with self.lock:
            force, hits = self.sim.run(n), self.sim.unexpected_contacts()
            msg = JointState(name=JOINTS, position=self.sim.q.tolist(), velocity=self.sim.qd.tolist(), effort=self.sim.effort.tolist())
        msg.header.stamp = stamp
        self.states.publish(msg)
        self.active.publish(JointTrajectoryControllerState(joint_names=JOINTS))
        self.force.publish(Float64(data=force))
        if hits:
            self.get_logger().error("COLLISION: " + ", ".join(f"{a} - {b}" for a, b in hits), throttle_duration_sec=1.0)

    def on_goal(self, goal):
        why = goal_error(goal.trajectory, self.now())
        if why:
            self.get_logger().error(f"goal rejected: {why}")
        return GoalResponse.REJECT if why else GoalResponse.ACCEPT

    def execute(self, handle):
        goal, start = handle.request, seconds(handle.request.trajectory.header.stamp)
        path = arrays(goal.trajectory)                          # before the lock: the physics goes on meanwhile
        with self.lock:
            motion = self.sim.start(*path, elapsed=self.now() - start if start else 0.0,
                                    path_tolerance=tolerances(PATH_TOLERANCE, goal.path_tolerance),
                                    goal_tolerance=tolerances(GOAL_TOLERANCE, goal.goal_tolerance),
                                    goal_time=seconds(goal.goal_time_tolerance) or GOAL_TIME)
        while not motion.result and rclpy.ok():
            if handle.is_cancel_requested:
                with self.lock:
                    if self.sim.motion is motion:
                        self.sim.stop("cancelled")
            time.sleep(0.005)
        if handle.is_cancel_requested:
            handle.canceled()
        elif motion.result == SUCCEEDED:
            handle.succeed()
        else:
            handle.abort()
        self.get_logger().info(f"trajectory {motion.result} after {motion.t:.2f} of {motion.path.t[-1]:.2f} s")
        return FollowJointTrajectory.Result(error_string=motion.result,
                                            error_code=RESULT_CODES.get(motion.result, FollowJointTrajectory.Result.INVALID_GOAL))


def main():
    # Unpacking the points of a long lane must not hold up the physics: on a busy computer /joint_states stopped for 0.6 s then,
    # and with it the run. Python lets a waiting thread in only every 5 ms, and the physics has to get in again after every
    # step of 1 ms: 10 steps took up to 50 ms. And a full garbage collection stops everything for ~40 ms: leave out what is here to stay
    sys.setswitchinterval(1e-4)
    rclpy.init()
    node = MujocoArm()
    gc.collect()
    gc.freeze()
    try:
        rclpy.spin(node, MultiThreadedExecutor(num_threads=4))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()

"""Tolerances that keep the arm from jumping when the computer freezes during a motion.

joint_trajectory_controller moves along a trajectory by the time since its last cycle. When its process stands still (out of
memory, a laptop falling asleep) it continues where the arm should be by now: after 2.7 s at 0.04 m/s one command was 11 cm
away. Nothing outside the controller can react to that in time. The controller itself can: with these tolerances in the goal
it does not send such a command, aborts the goal and holds the position.

    FollowJointTrajectory.Goal(trajectory=trajectory, **goal_tolerances(t, q, max_lag))
"""
import numpy as np

from window_washer.contact_force import JOINTS

MARGIN = 0.005             # [rad] path tolerance of a joint that stands still
GOAL_TOLERANCE = 0.01      # [rad] per joint at the end
# The path tolerance counts only before the last point. After it the controller sends the last point, however far away, until
# this time is over: about one cycle. Not 0, that means the controller's default (0.5 s).
GOAL_TIME = 0.001          # [s]


def path_tolerance(t, q, max_lag):
    """Path tolerance [rad] of each joint for a trajectory: times t (n,) [s], joints q (n, 7) [rad].

    max_lag [s] of the FASTEST motion of the joint in this trajectory: a goal has only one tolerance per joint, so where the
    arm is slower (approach to the glass) a longer freeze passes and the arm catches up that distance in one command.
    """
    speed = np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]
    tolerance = speed.max(axis=0) * max_lag + MARGIN
    if not (max_lag > 0 and np.isfinite(tolerance).all()):       # the controller would silently use its defaults
        raise ValueError(f"no path tolerance from max_lag={max_lag} and this trajectory")
    return tolerance


def goal_tolerances(t, q, max_lag):
    """All tolerance fields of a FollowJointTrajectory goal, as a dict. max_lag: the parameter of config/poc.yaml."""
    from builtin_interfaces.msg import Duration                  # only here: the rest of the module works without ROS
    from control_msgs.msg import JointTolerance

    return {
        "path_tolerance": [JointTolerance(name=j, position=float(x)) for j, x in zip(JOINTS, path_tolerance(t, q, max_lag), strict=True)],
        "goal_tolerance": [JointTolerance(name=j, position=GOAL_TOLERANCE) for j in JOINTS],
        "goal_time_tolerance": Duration(nanosec=round(GOAL_TIME * 1e9)),
    }

"""Path tolerances that keep the arm from jumping when the computer freezes during a motion.

joint_trajectory_controller moves along a trajectory by the time since its last cycle. When its process stands still (out of
memory, a laptop falling asleep) it continues where the arm should be by now: after 2.7 s at 0.04 m/s one command was 11 cm
away. Nothing outside the controller can react to that in time, but the controller itself does not send a command, aborts
the goal and holds the position when the arm is further from the path than the goal's path_tolerance.
"""
import numpy as np

MAX_LAG = 0.3         # [s] the arm may be this far behind the path: a jump is at most this much motion ...
MARGIN = 0.01         # [rad] ... plus this, for slow joints


def path_tolerance(t, q):
    """Path tolerance [rad] of each joint for a trajectory: times t (n,) [s], joints q (n, 7) [rad]."""
    speed = np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]
    return speed.max(axis=0) * MAX_LAG + MARGIN

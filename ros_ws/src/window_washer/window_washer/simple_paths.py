"""Two timed joint paths that need no planner, without ROS: straight back from the surface after a stop, and a straight line in
the joints between the view poses, while nobody knows yet where the window is. Both are checked by safety.py before they run."""
import numpy as np

from window_washer.lane_planner import APPROACH_SPEED, speed_profile


def straight_back(window, q, arm, distance):
    """(t, q (n, 7)): the TCP moves from joints q (7,) by `distance` [m] along the normal of the window, away from it, slowly
    and without turning. arm: kinematics.ArmKinematics. ValueError if the arm cannot do that."""
    (p,), (R,) = arm.fk(np.reshape(q, (1, 7)))
    t, s = speed_profile(distance, APPROACH_SPEED)
    path = [np.asarray(q, float)]
    for x in s[1:]:
        (qi,), (ok,) = arm.ik(path[-1][None], p + x * window.normal, R)
        if not ok:
            raise ValueError(f"the arm cannot go straight back from the surface, only {1000 * x:.0f} mm: move it by hand")
        path.append(qi)
    return t, np.array(path)


def joint_line(start, goal, arm, tcp_speed, joint_speed):
    """(t, q (n, 7)): every joint turns evenly from `start` to `goal`, with the TCP and the joints within the two speeds.
    A single point if the arm is there already."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    turn = np.abs(goal - start).max()
    if turn < 1e-3:
        return np.zeros(1), start[None]
    x = np.linspace(0, 1, 2 + int(turn / 0.01))
    p, _ = arm.fk(start + x[:, None] * (goal - start))
    fastest = np.linalg.norm(np.diff(p, axis=0), axis=1).max() * (len(x) - 1)       # [m] of the TCP per whole line, where it is fastest
    length = max(fastest, turn * tcp_speed / joint_speed)
    t, s = speed_profile(length, tcp_speed)
    return t, start + (s / length)[:, None] * (goal - start)

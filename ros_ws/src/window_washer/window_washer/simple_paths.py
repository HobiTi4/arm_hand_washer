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
            raise ValueError(f"out of reach after {1000 * x:.0f} mm")
        path.append(qi)
    return t, np.array(path)


def joint_line(start, goal, kin, speed, joint_speed):
    """(t, q (n, 7)): every joint turns evenly from `start` to `goal`; no point of the arm or the tool is faster than `speed`
    [m/s], no joint than `joint_speed` [rad/s]. kin: safety.SafetyModel. A single point if the arm is there already."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    turn = np.abs(goal - start).max()
    if turn < 1e-3:
        return np.zeros(1), start[None]
    x = np.linspace(0, 1, 2 + int(turn / 0.01))
    tcp, _, points = kin.path(start + x[:, None] * (goal - start))
    points = np.concatenate([tcp[:, None], points], axis=1)
    fastest = np.linalg.norm(np.diff(points, axis=0), axis=2).max() * (len(x) - 1)  # [m] of the fastest point per whole line
    length = max(fastest, turn * speed / joint_speed)
    t, s = speed_profile(length, speed)
    return t, start + (s / length)[:, None] * (goal - start)

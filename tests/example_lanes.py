"""Timed lanes in the simulated scene for the tests, made with simlib.ik only (not with the planner)."""
from dataclasses import replace

import numpy as np
import simlib
from window_washer.strokes import APPROACH_DIST, tcp_rotation
from window_washer.window import Window
from window_washer.wipe_plan import LanePath, WipePlan

WINDOW = Window.from_yaml(simlib.WINDOW_SIM)
MODEL = simlib.load_scene()                                # one model for all IK calls
V_TOP = 0.48
# Joints at the approach pose of lanes that are continuous and free of collisions (found by random restarts).
# press: 5 mm behind the glass down to v = -0.48; dry run: 5 cm in front of it, down to v = -0.33
PRESS_STARTS = {-0.255: [1.836, -0.371, -0.78, 1.656, -2.142, 0.921, -0.111],
                -0.085: [-2.37, 0.461, 2.749, 1.537, -1.971, 0.32, 0.075],
                0.085: [-0.497, -0.416, 0.251, 1.561, 1.935, 0.21, 2.977]}
DRY_STARTS = {-0.255: [1.842, -0.483, -0.608, 1.528, -2.18, 1.09, -0.185],
              0.255: [1.035, -0.894, -0.889, 1.488, -0.694, 0.016, -1.615]}

# Poses far from the window: end of a lane -> VIA -> start of the next one keeps the whole arm in front of the glass
VIAS = {(-0.255, -0.085): [2.55, 1.25, 2.35, 2.01, -1.55, 1.97, -1.75], (-0.085, 0.085): [0.57, -0.94, 2.07, 1.55, 0.07, 1.9, -2.14]}


def lane_at(points, window=WINDOW, q0=simlib.WORK_Q, drag_deg=10.0):
    """Joints (n, 7) with the TCP at the points (n, 3) = (u, v, distance in front of the surface) of the window."""
    m, d = MODEL
    d.qpos[:] = 0
    b = d.body("link_base")
    simlib.mujoco.mj_kinematics(m, d)
    R0, p0 = b.xmat.reshape(3, 3).copy(), b.xpos.copy()
    R, q, out = R0 @ tcp_rotation(window, drag_deg), q0, []
    for u, v, w in points:
        q, err = simlib.ik(m, d, "tool_tcp", p0 + R0 @ (window.to_frame(u, v) + w * window.normal), R, q0=q, tol=1e-7)
        assert err < 1e-5, f"no IK at {u, v, w}"
        out.append(q)
    return np.array(out)


def make_lane(u, press_depth=0.005, speed=0.04, approach_speed=0.015, retract_speed=0.015, dt=0.1, v_top=V_TOP, v_bottom=-0.48, q0=None, **kwargs):
    """LanePath of one lane: approach, wipe, retract, each with a smooth start and stop (cosine speed profile)."""
    off = max(APPROACH_DIST, -press_depth)
    corners = np.array([[u, v_top, off], [u, v_top, -press_depth], [u, v_bottom, -press_depth], [u, v_bottom, off]])
    points, times = [corners[:1]], [np.zeros(1)]
    for a, b, peak in zip(corners[:-1], corners[1:], (approach_speed, speed, retract_speed), strict=True):
        duration = np.pi / 2 * np.linalg.norm(b - a) / peak
        s = np.linspace(0, 1, int(np.ceil(duration / dt)) + 1)[1:]          # empty for the approach of a dry run
        points.append(a + (0.5 - 0.5 * np.cos(np.pi * s))[:, None] * (b - a))
        times.append(np.concatenate(times)[-1] + duration * s)
    if q0 is None:
        q0 = (PRESS_STARTS if press_depth >= 0 else DRY_STARTS)[u]
    wiping = np.repeat([False, True, False], [len(points[1]), len(points[2]) + 1, len(points[3])])
    return LanePath(u, v_top, v_bottom, np.concatenate(times), lane_at(np.concatenate(points), q0=np.array(q0), **kwargs), wiping)


def make_plan(press_depth=0.005, **kwargs):
    us = PRESS_STARTS if press_depth >= 0 else DRY_STARTS
    lanes = tuple(replace(make_lane(u, press_depth, v_bottom=-0.48 if press_depth >= 0 else -0.33, **kwargs), number=i, total=len(us))
                  for i, u in enumerate(us, 1))
    return WipePlan(WINDOW, press_depth, lanes, 0.7)


def make_transfer(q0, q1, speed=0.04, n=500):
    """(t, q) straight in the joints from q0 to q1 with smooth start and stop, the TCP at most at `speed`."""
    m, d = MODEL
    s, tcp = np.linspace(0, 1, n), []
    q = q0 + (0.5 - 0.5 * np.cos(np.pi * s))[:, None] * (q1 - q0)
    for d.qpos[:7] in q:
        simlib.mujoco.mj_kinematics(m, d)
        tcp.append(d.site("tool_tcp").xpos.copy())
    return s * np.linalg.norm(np.diff(tcp, axis=0), axis=1).max() / s[1] / speed, q

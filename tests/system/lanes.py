"""Short test lanes without the lane planner: IK of straight TCP lines in front of the window, checked by MoveIt."""
import numpy as np
import simlib
from window_washer.strokes import tcp_rotation
from window_washer.wipe_plan import LanePath


def tcp_line(window, u, v_top, v_bottom, depth, approach, speed=0.05, dt=0.05):
    """(t, p, contact) of a TCP path approach -> top -> bottom -> retract, each leg with a smooth start and stop."""
    corners = [window.to_frame(u, v) - z * window.normal
               for v, z in ((v_top, -approach), (v_top, depth), (v_bottom, depth), (v_bottom, -approach))]
    t, p, contact = [0.0], [corners[0]], [False]
    for i, v_max in enumerate((0.02, speed, 0.02)):
        a, b = corners[i], corners[i + 1]
        n = int(np.ceil(np.linalg.norm(b - a) * np.pi / 2 / v_max / dt))        # cosine profile: peak = pi/2 * mean speed
        for k in range(1, n + 1):
            t.append(t[-1] + dt)
            p.append(a + (b - a) * (1 - np.cos(np.pi * k / n)) / 2)
            contact.append(i == 1 or (i == 0 and k == n))
    return np.array(t), np.array(p), np.array(contact) & (depth >= 0)


def make_lane(are_valid, window, u, v_top, v_bottom, depth=-0.02, approach=0.04, seed=0, near=None):
    """A LanePath that MoveIt accepts at every point. `near`: joint positions to start the search from."""
    m, d = simlib.load_scene(simlib.TOOL_XML)                                    # world = link_base
    t, p, contact = tcp_line(window, u, v_top, v_bottom, depth, approach)
    R, rng = tcp_rotation(window, 10.0), np.random.default_rng(seed)
    seeds = [simlib.WORK_Q if near is None else near] + [rng.uniform(-3.0, 3.0, 7) for _ in range(300)]
    for q in seeds:
        path = []
        for x in p:
            q, err = simlib.ik(m, d, "tool_tcp", x, R, q0=q)
            if err > 1e-5 or np.abs(q).max() > 3.1 or (path and np.abs(q - path[-1]).max() > 0.05):
                break
            path.append(q)
        if len(path) == len(p) and all(are_valid(path[::10])) and all(are_valid(path)):
            return LanePath(u, v_top, v_bottom, t, np.array(path), contact)
    raise AssertionError(f"no test lane at u={u}")

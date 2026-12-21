"""Wiping strokes for the scene window in MuJoCo (no ROS): every waypoint and every 4 cm of every lane is reachable
without collisions, self-collisions included (arm links checked through their meshes, as MoveIt does).

Without the default drag angle the tool stem hits the window sill in the last centimetres of the lanes.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim" / "xarm7_window_head" / "scripts"))
sys.path.insert(0, str(ROOT / "ros_ws" / "src" / "window_washer"))
import simlib  # noqa: E402
from window_washer.strokes import DRAG_DEG, lane_offsets, tcp_rotation, wipe_strokes  # noqa: E402
from window_washer.window import Window  # noqa: E402

WINDOW_SIM = ROOT / "ros_ws" / "src" / "window_washer_description" / "config" / "window_sim.yaml"
IK_TOL = 1e-5
BLADE_ON_GLASS = ("glass", "tool_rubber")


@pytest.fixture(scope="module")
def scene():
    m, d = simlib.load_scene(self_collisions=True)
    b = d.body("link_base")
    to_world = lambda p, R: (b.xmat.reshape(3, 3) @ p + b.xpos, b.xmat.reshape(3, 3) @ R)
    rng = np.random.default_rng(0)
    lo, hi = np.maximum(m.jnt_range[:7, 0], -np.pi), np.minimum(m.jnt_range[:7, 1], np.pi)
    seeds = [simlib.WORK_Q] + [rng.uniform(lo, hi) for _ in range(29)]      # the lane tops need many restarts
    return m, d, Window.from_yaml(WINDOW_SIM), to_world, seeds


def solve(m, d, p, R, q_prev, seeds):
    """First collision-free IK solution (previous solution first, then the seeds) -> (q, contacts), or (None, contacts
    of the last IK solution found) if there is none. The blade on the glass does not count as a collision."""
    found = set()
    for s in [q_prev, *seeds]:
        q, err = simlib.ik(m, d, "tool_tcp", p, R, q0=s)
        if err > IK_TOL:
            continue
        found = simlib.contacts(m, d, q)
        if not found - {BLADE_ON_GLASS}:
            return q, found
    return None, found


def test_every_waypoint_is_reachable_without_collisions(scene):
    m, d, win, to_world, seeds = scene
    strokes = wipe_strokes(win)
    assert len(strokes) == 4
    q = simlib.WORK_Q
    for i, stroke in enumerate(strokes):
        for w in stroke:
            q_new, found = solve(m, d, *to_world(w.position, w.rotation), q, seeds)
            assert q_new is not None, f"lane {i} {w.label}: no collision-free IK, contacts {found}"
            assert np.all(q_new >= m.jnt_range[:7, 0]) and np.all(q_new <= m.jnt_range[:7, 1])
            assert (BLADE_ON_GLASS in found) == w.in_contact, f"lane {i} {w.label}: blade on glass is {not w.in_contact}"
            q = q_new


def lane_failures(scene, drag_deg, step=0.04, depth=0.005, margin=0.02):
    """[(lane u, height v, contacts)] of the press poses down every lane that have no collision-free IK."""
    m, d, win, to_world, seeds = scene
    R = tcp_rotation(win, drag_deg)
    bad = []
    for u in lane_offsets(win.width):
        q = simlib.WORK_Q
        for v in np.arange(win.height / 2 - margin, -win.height / 2 + margin - 1e-9, -step):
            q_new, found = solve(m, d, *to_world(win.to_frame(u, v) - depth * win.normal, R), q, seeds)
            if q_new is None:
                bad.append((round(u, 3), round(v, 3), found))
            else:
                q = q_new
    return bad


def test_whole_lanes_are_reachable_with_the_default_drag(scene):
    assert lane_failures(scene, drag_deg=DRAG_DEG) == []


def test_without_drag_the_stem_hits_the_sill_at_the_lane_bottom(scene):
    bad = lane_failures(scene, drag_deg=0.0)
    assert bad, "drag 0 now reaches the bottom: the default drag may be unnecessary"
    assert all(v < -0.4 for _, v, _ in bad), bad                      # only the last centimetres of the lanes
    assert all(("sill", "tool_stem") in found for *_, found in bad if found), bad

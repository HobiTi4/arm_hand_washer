"""Wiping strokes for the scene window in MuJoCo (no ROS): IK for every waypoint and what the arm touches there.

Documented state of the current scene (default stroke parameters, drag 0): 4 lanes; the top of every lane is
reachable, the bottom of none:
- outer lanes (u = +-0.255 m): reachable and collision-free down to ~1.01 m (world z); at the lane bottom (0.97 m)
  every IK solution puts the tool stem into the window sill (the sill sticks out 0.195 m towards the robot and the
  flange hangs ~0.21 m below the blade).
- inner lanes (u = +-0.085 m): collision-free only down to ~1.33 m; lower, links 4-7 hit the robot stand, because
  the flange has to be ~0.17 m in front of the base axis and below the base top (the glass bottom, 0.95 m, is below
  link_base at 1.00 m). The lane bottom is at the edge of reach: IK finds no solution there from these seeds
  (the rare solutions found with 30 more random restarts hit the stand too).
If the scene or the tool changes, update EXPECTED / LOWEST_OK from what this test reports.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim" / "xarm7_window_head" / "scripts"))
sys.path.insert(0, str(ROOT / "ros_ws" / "src" / "window_washer"))
import simlib  # noqa: E402
from window_washer.strokes import lane_offsets, tcp_rotation, wipe_strokes  # noqa: E402
from window_washer.window import Window  # noqa: E402

SCENE_XML = ROOT / "sim" / "xarm7_window_head" / "mjcf" / "scene_window.xml"
WINDOW_SIM = ROOT / "ros_ws" / "src" / "window_washer_description" / "config" / "window_sim.yaml"
IK_TOL = 1e-5
N_SEEDS = 12               # IK restarts per pose (WORK_Q + fixed random seeds) when the previous solution fails

# status of the waypoints that are not "ok" in the current scene: (lane index, label) -> what goes wrong
EXPECTED = {(0, "press_end"): "hits sill", (0, "retract"): "hits sill",
            (1, "press_end"): "no IK", (1, "retract"): "no IK",
            (2, "press_end"): "no IK", (2, "retract"): "no IK",
            (3, "press_end"): "hits sill", (3, "retract"): "hits sill"}
LOWEST_OK = [1.01, 1.33, 1.33, 1.01]     # lowest collision-free press height per lane [m, world z], +-PROFILE_STEP
PROFILE_STEP = 0.04


def load():
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def to_world(d, p, R):
    """Pose in link_base (the window's frame_id) -> world."""
    b = d.body("link_base")
    Rb = b.xmat.reshape(3, 3)
    return Rb @ p + b.xpos, Rb @ R


def seeds(m):
    rng = np.random.default_rng(0)
    lo, hi = np.maximum(m.jnt_range[:7, 0], -np.pi), np.minimum(m.jnt_range[:7, 1], np.pi)
    return [simlib.WORK_Q] + [rng.uniform(lo, hi) for _ in range(N_SEEDS - 1)]


def touches(m, d, q, press):
    """Contact pairs (geom name, or body name for unnamed arm geoms) at q, except blade<->glass if `press`."""
    d.qpos[:7] = q
    d.qpos[7] = 0.0                                    # blade compliance at rest: tool_tcp is the rigid TCP
    mujoco.mj_forward(m, d)
    name = lambda g: m.geom(g).name or m.body(m.geom_bodyid[g]).name
    pairs = {tuple(sorted((name(c.geom1), name(c.geom2)))) for c in d.contact[:d.ncon]}
    return pairs - {("glass", "tool_rubber")} if press else pairs, ("glass", "tool_rubber") in pairs


def solve(m, d, p, R, press, q_prev, seed_list):
    """IK for one world pose: the previous solution first, then the seeds; the first collision-free solution wins.

    Returns (q, ik error, bad contact pairs, rubber on the glass). Without a collision-free solution: the one
    with the fewest bad pairs among those IK solved (or the last attempt)."""
    best = None
    for s in [q_prev, *seed_list]:
        q, err = simlib.ik(m, d, "tool_tcp", p, R, q0=s)
        if err > IK_TOL:
            best = best or (q, err, set(), False)
            continue
        bad, rubber = touches(m, d, q, press)
        if not bad:
            return q, err, bad, rubber
        if best is None or best[1] > IK_TOL or len(bad) < len(best[2]):
            best = (q, err, bad, rubber)
    return best


def solve_strokes(m, d, strokes):
    """[(lane, waypoint, world position, q, err, bad pairs, rubber on glass)] for all waypoints, in order."""
    out, q, sl = [], simlib.WORK_Q, seeds(m)
    for i, stroke in enumerate(strokes):
        for w in stroke:
            p, R = to_world(d, w.position, w.rotation)
            q, err, bad, rubber = solve(m, d, p, R, w.in_contact, q, sl)
            out.append((i, w, p, q, err, bad, rubber))
    return out


def lane_profile(m, d, win, u, step=PROFILE_STEP, depth=0.005, margin=0.02):
    """[(world position, ok)] down one lane at press depth, from the top to the bottom margin."""
    R = tcp_rotation(win)
    out, q, sl = [], simlib.WORK_Q, seeds(m)
    for v in np.arange(win.height / 2 - margin, -win.height / 2 + margin - 1e-9, -step):
        p, Rw = to_world(d, win.to_frame(u, v) - depth * win.normal, R)
        q, err, bad, _ = solve(m, d, p, Rw, True, q, sl)
        out.append((p, err <= IK_TOL and not bad))
    return out


@pytest.fixture(scope="module")
def scene():
    m, d = load()
    win = Window.from_yaml(WINDOW_SIM)
    return m, d, win, solve_strokes(m, d, wipe_strokes(win))


def test_scene_window_gives_four_lanes(scene):
    *_, res = scene
    assert len(res) == 16
    assert sorted({i for i, *_ in res}) == [0, 1, 2, 3]


def status(m, err, bad):
    """"ok", "no IK", or "hits <scene geoms>" for one solved pose."""
    if err > IK_TOL:
        return "no IK"
    scene_geoms = {m.geom(g).name for g in range(m.ngeom) if m.geom_conaffinity[g]}     # floor, stand, window
    return "hits " + ", ".join(sorted({n for pair in bad for n in pair} & scene_geoms)) if bad else "ok"


def test_waypoint_status_matches_the_documented_state(scene):
    m, _, _, res = scene
    got = {(i, w.label): status(m, err, bad) for i, w, p, q, err, bad, rubber in res}
    assert {k: v for k, v in got.items() if v != "ok"} == EXPECTED, "\n".join(f"{k}: {v}" for k, v in got.items())
    for i, w, p, q, err, bad, rubber in res:
        assert np.all(q >= m.jnt_range[:7, 0]) and np.all(q <= m.jnt_range[:7, 1]), (i, w.label, q)
        if got[(i, w.label)] == "ok":
            assert rubber == w.in_contact, (i, w.label)       # blade on the glass exactly at the press waypoints


def test_lowest_collision_free_height_per_lane(scene):
    m, d, win, _ = scene
    lowest = []
    for u in lane_offsets(win.width):
        prof = lane_profile(m, d, win, u)
        ok_z = [p[2] for p, ok in prof if ok]
        assert prof[0][1], f"lane top not reachable at u={u:.3f}"
        lowest.append(min(ok_z))
    assert np.allclose(lowest, LOWEST_OK, atol=PROFILE_STEP + 1e-6), [round(z, 3) for z in lowest]

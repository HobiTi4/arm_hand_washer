"""Plans for simulated windows in MuJoCo (no ROS), collisions checked as MoveIt does: every sample of every lane is
collision-free, follows the surface at the asked depth and speed, keeps the joint limits and the margin to the stand."""
import re
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import simlib
from make_scene import make_scene
from test_safety import KIN, LIMITS
from window_washer.kinematics import ArmKinematics
from window_washer.lane_planner import APPROACH_SPEED, JOINT_MARGIN, MAX_JOINT_ACCEL, MAX_JOINT_SPEED, plan_wipe
from window_washer.safety import check_plan
from window_washer.scene_objects import STAND_MARGIN, load_params, stand_box
from window_washer.window import Window

ARM = ArmKinematics(simlib.TOOL_XML)
SPEED = 0.04
INNER_LANES_CUT = {1: "bottom", 2: "bottom"}                  # there the wrist meets the stand
# name -> (make_scene arguments, press_depth, smallest coverage, lanes known to be cut short; None = not specified)
CASES = {
    "scene_window": (dict(), 0.005, 0.85, INNER_LANES_CUT),
    "scene_window_dry_run": (dict(), -0.05, 0.82, INNER_LANES_CUT),
    "80_cm": (dict(distance=0.80), 0.005, 0.911, {}),         # the best place for the arm: both runs are complete
    "80_cm_dry_run": (dict(distance=0.80), -0.05, 0.911, {}),
    "small_turned_shifted": (dict(distance=0.78, offset_y=0.10, width=0.6, height=0.7, yaw_deg=5), 0.005, 0.80, None),
    "wide_leaning_board": (dict(kind="board", distance=0.80, center_height=0.40, width=1.2, height=0.8, tilt_deg=4),
                           0.005, 0.85, None),
    "larger_than_the_arm_reaches": (dict(distance=0.80, width=1.8, height=1.2, center_height=0.45), 0.005, 0.5, None),
}


def with_moveit_stand(paths):
    """The scene file with the stand as MoveIt has it: larger by STAND_MARGIN."""
    tree = ET.parse(paths.mjcf)
    stand = next(g for g in tree.iter("geom") if g.get("name") == "stand")
    base = next(b for b in tree.iter("body") if b.get("name") == "arm_mount").get("pos")
    box = stand_box(load_params(paths.surroundings)["stand_size"])
    stand.set("size", " ".join(map(str, box.size / 2)))
    stand.set("pos", " ".join(map(str, box.position + np.array(base.split(), float))))
    tree.write(paths.mjcf)
    return paths.mjcf


@pytest.fixture(scope="module", params=CASES)
def case(request, tmp_path_factory):
    args, press_depth, least, cut = CASES[request.param]
    paths = make_scene(tmp_path_factory.mktemp("scene"), **args)
    window, real = Window.from_yaml(paths.window), simlib.load_scene(paths.mjcf, self_collisions=True)
    m, d = simlib.load_scene(with_moveit_stand(paths), self_collisions=True)
    hits = lambda q: simlib.contacts(m, d, q) - {("glass", "tool_rubber")}
    plan = plan_wipe(window, lambda q: not hits(q), ARM, press_depth, SPEED, simlib.WORK_Q)
    return SimpleNamespace(window=window, press_depth=press_depth, least=least, cut=cut, hits=hits, plan=plan, real=real)


def test_plan_passes_the_safety_checks(case):
    assert check_plan(case.plan, LIMITS, KIN) == []


def test_plan_covers_the_window_and_says_what_is_left_out(case):
    plan, n = case.plan, len(case.plan.lanes)
    full = (case.window.width - 0.04) * (case.window.height - 0.04) / (case.window.width * case.window.height)
    assert case.least <= plan.coverage <= full + 1e-9
    assert (plan.coverage > full - 1e-9) == (plan.notes == ())
    assert plan.press_depth == case.press_depth and plan.window is case.window
    assert np.all(np.diff([lane.u for lane in plan.lanes]) > 0)
    for i, part in (case.cut or {}).items():
        assert any(f"lane {i + 1} of {n}" in note and part in note for note in plan.notes), plan.notes
    if case.cut == {}:
        assert plan.notes == ()


def test_every_part_that_is_left_out_is_named(case):
    """The operator decides by these notes, most of all in front of a surface that is larger than the arm reaches."""
    plan, w, margin = case.plan, case.window, 0.02
    said = [re.fullmatch(r"lane (\d+) of (\d+) from the left \(u = (\S+) m\): (?:the (top|bottom) (\d+) cm are left out|(not wiped)), .+", note)
            for note in plan.notes]
    assert all(said), plan.notes
    whole = {float(m[3]) for m in said if m[6]}                  # lanes that are not wiped at all
    ends = {(float(m[3]), m[4]): int(m[5]) for m in said if m[4]}
    for lane in plan.lanes:
        for end, missing in ("top", w.height / 2 - margin - lane.v_top), ("bottom", lane.v_bottom + w.height / 2 - margin):
            assert ends.pop((round(lane.u, 3), end), 0) == pytest.approx(100 * missing, abs=1.0), f"{end} of the lane at {lane.u:+.3f} m"
    assert not ends
    u = np.sort([*(lane.u for lane in plan.lanes), *whole])     # all lanes together leave no gap over the whole width
    assert np.diff(u).max(initial=0) <= 0.25 and u[0] - 0.125 == pytest.approx(-w.width / 2 + margin, abs=1e-3) == -(u[-1] + 0.125)
    if w.width == 1.8:
        assert len(whole) == 2 and len(plan.lanes) == 6 and np.abs([*whole]).min() > np.abs([lane.u for lane in plan.lanes]).max()
        assert plan.coverage < 0.65


def test_every_sample_is_collision_free_and_within_the_joint_limits(case):
    for lane in case.plan.lanes:
        hit = [case.hits(q) for q in lane.q]
        assert not any(hit), next(h for h in hit if h)
        assert min((lane.q - ARM.lower).min(), (ARM.upper - lane.q).min()) > 0.8 * JOINT_MARGIN - 1e-9


def test_lanes_keep_the_margin_to_the_real_stand(case):
    """Measured between the arm's meshes and the stand of the scene itself, without the planner's collision check."""
    m, d = case.real
    stand, line = m.geom("stand").id, np.zeros(6)
    moving = [g for g in range(m.ngeom) if m.geom_contype[g] & 2 and m.body(m.geom_bodyid[g]).name not in ("link_base", "link1")]
    assert len(moving) > 8
    gap = np.inf
    for q in (q for lane in case.plan.lanes for q in lane.q):
        d.qpos[:7] = q
        mujoco.mj_kinematics(m, d)
        gap = min(gap, *(mujoco.mj_geomDistance(m, d, g, stand, 0.1, line) for g in moving))
    assert gap > STAND_MARGIN - 1e-4


def test_blade_follows_the_lane_at_the_asked_depth_and_speed(case):
    R_tcp = np.column_stack([-case.window.rotation[:, 0], case.window.rotation[:, 1], -case.window.rotation[:, 2]])
    for lane in case.plan.lanes:
        assert lane.t[0] == 0 and np.all(np.diff(lane.t) > 0) and np.diff(lane.t).max() <= 0.05 + 1e-9
        assert lane.q.shape == (len(lane.t), 7) and lane.wiping.dtype == bool and lane.wiping.shape == lane.t.shape
        p, R = ARM.fk(lane.q)
        u, v, off = ((p - case.window.position) @ case.window.rotation).T
        assert np.allclose(u, lane.u, atol=1e-5)
        assert np.all(np.abs(u) + 0.125 <= case.window.width / 2 - 0.02 + 1e-5)
        blade, tilt = R[:, :, 0], np.degrees(np.arccos(np.einsum("nij,ij->nj", R, R_tcp)[:, 2]))
        assert np.allclose(blade, R_tcp[:, 0], atol=1e-5) and np.allclose(tilt, 10.0, atol=1e-2)
        # approach -> press_start -> press_end -> retract
        on = lane.wiping
        assert not on[0] and not on[-1] and np.count_nonzero(np.diff(on.astype(int))) == 2
        assert np.allclose(off[on], -case.press_depth, atol=1e-5)
        if case.press_depth > -0.02:                          # wiping starts with the sample at press_start itself
            assert off[np.flatnonzero(on)[0] - 1] > -case.press_depth + 3e-6
        assert np.allclose(off[[0, -1]], max(0.02, -case.press_depth), atol=1e-5)
        assert np.allclose(v[on][[0, -1]], [lane.v_top, lane.v_bottom], atol=2e-4)      # dry run: from the 2nd sample
        assert np.allclose(v[~on & (lane.t < 5)], lane.v_top, atol=1e-5)
        # speeds: from rest, constant along the lane, slow towards and away from the surface
        dt = np.diff(lane.t)
        speed = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
        assert speed.max() < SPEED * 1.001 and np.median(speed) == pytest.approx(SPEED, rel=1e-3)
        assert np.abs(np.diff(off) / dt).max() <= APPROACH_SPEED * 1.001
        qd = np.diff(lane.q, axis=0) / dt[:, None]
        assert np.abs(qd).max() <= MAX_JOINT_SPEED and np.abs(np.diff(qd, axis=0) / dt[1:, None]).max() <= MAX_JOINT_ACCEL
        assert np.abs(qd[[0, -1]]).max() < 0.03                                          # at rest at both ends

"""Plans for simulated windows in MuJoCo (no ROS), collisions checked as MoveIt does: every sample of every lane is
collision-free, follows the surface at the asked depth and speed, and keeps the joint limits."""
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import simlib
from window_washer.kinematics import ArmKinematics
from window_washer.lane_planner import APPROACH_SPEED, JOINT_MARGIN, MAX_JOINT_ACCEL, MAX_JOINT_SPEED, plan_wipe
from window_washer.scene_objects import load_params, window_boxes
from window_washer.window import Window, matrix_from_quat_xyzw, quat_xyzw_from_matrix

ARM = ArmKinematics(simlib.TOOL_XML)
WIN = Window.from_yaml(simlib.WINDOW_SIM)
SPEED = 0.04
# name -> (window, press_depth, smallest coverage, lane -> part that is known to be out of reach)
CASES = {
    "scene_window": (WIN, 0.005, 0.911, {}),
    # 5 cm off the glass the wrist hits the stand at the bottom of the inner lanes
    "dry_run": (WIN, -0.05, 0.82, {1: "bottom", 2: "bottom"}),
    "small_turned_shifted": (Window(np.array([0.78, 0.10, 0.45]), matrix_from_quat_xyzw([0, 0, 0.0436, 0.9990]) @ WIN.rotation,
                                    0.6, 0.7), 0.005, 0.80, None),
    "wide_leaning": (Window(np.array([0.80, 0.0, 0.40]), matrix_from_quat_xyzw([0, -0.0349, 0, 0.9994]) @ WIN.rotation,
                            1.2, 0.8, kind="board"), 0.005, 0.85, None),
}
GEOMS = {"window_glass": "glass", "window_frame_top": "frame_top", "window_frame_bottom": "frame_bottom",
         "window_frame_pos_x": "frame_right", "window_frame_neg_x": "frame_left", "window_sill": "sill"}


def scene_of(window, path):
    """The simulated scene with its window (frame, sill, glass) moved and resized to `window`."""
    root = ET.parse(simlib.SCENE_XML).getroot()
    root.find("compiler").set("meshdir", str(simlib.SIM / "meshes"))
    params = load_params(simlib.CONFIG / "scene_sim.yaml")
    params.pop("stand_size")
    body = next(b for b in root.iter("body") if b.get("name") == "window")
    body.set("pos", next(b for b in root.iter("body") if b.get("name") == "arm_mount").get("pos"))
    geoms = {g.get("name"): g for g in body.findall("geom")}
    for box in (b for b in window_boxes(window, **params) if b.name in GEOMS):
        x, y, z, w = quat_xyzw_from_matrix(box.rotation)
        for key, value in (("pos", box.position), ("quat", (w, x, y, z)), ("size", box.size / 2)):
            geoms[GEOMS[box.name]].set(key, " ".join(f"{v:.6f}" for v in value))
    path.write_text(ET.tostring(root, encoding="unicode"))
    return simlib.load_scene(path, self_collisions=True)


@pytest.fixture(scope="module", params=CASES)
def case(request, tmp_path_factory):
    window, press_depth, least, parts = CASES[request.param]
    m, d = scene_of(window, tmp_path_factory.mktemp("scene") / "scene.xml")
    hits = lambda q: simlib.contacts(m, d, q) - {("glass", "tool_rubber")}
    plan = plan_wipe(window, lambda q: not hits(q), ARM, press_depth, SPEED, simlib.WORK_Q)
    return SimpleNamespace(window=window, press_depth=press_depth, least=least, parts=parts, hits=hits, plan=plan)


def test_plan_covers_the_window_and_says_what_is_left_out(case):
    plan, n = case.plan, len(case.plan.lanes)
    full = (case.window.width - 0.04) * (case.window.height - 0.04) / (case.window.width * case.window.height)
    assert case.least <= plan.coverage <= full + 1e-9
    assert (plan.coverage > full - 1e-9) == (plan.notes == ())
    assert plan.press_depth == case.press_depth and plan.window is case.window
    assert np.all(np.diff([lane.u for lane in plan.lanes]) > 0)
    for i, part in (case.parts or {}).items():
        assert any(f"lane {i + 1} of {n}" in note and part in note for note in plan.notes), plan.notes


def test_every_sample_is_collision_free_and_within_the_joint_limits(case):
    for lane in case.plan.lanes:
        hit = [case.hits(q) for q in lane.q]
        assert not any(hit), next(h for h in hit if h)
        assert min((lane.q - ARM.lower).min(), (ARM.upper - lane.q).min()) > 0.8 * JOINT_MARGIN - 1e-9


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

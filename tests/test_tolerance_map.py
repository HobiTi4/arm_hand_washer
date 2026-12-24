"""tolerance_map.py: the error is applied the right way round, the force follows it, and the operator's table is safe."""
from itertools import product

import numpy as np
import pytest
import simlib
import tolerance_map as tm
from tolerance_map import Case, Result
from window_washer.scene_objects import load_params, stand_box
from window_washer.strokes import BLADE_LENGTH, wipe_strokes
from window_washer.window import Window

SMALL = dict(width=0.29, height=0.30)                       # one short lane
WIN = Window.from_yaml(simlib.WINDOW_SIM)


def plane_distance(window, points):
    return (points - window.position) @ window.normal


def test_positive_error_means_the_real_surface_is_closer_to_the_robot_than_measured():
    measured = tm.measured_window(WIN, Case("window", 5, normal=3))
    assert plane_distance(measured, WIN.position) == pytest.approx(0.003)
    assert np.linalg.norm(WIN.position[:2]) < np.linalg.norm(measured.position[:2])


@pytest.mark.parametrize("case", [Case("window", 5, normal=-2), Case("window", 5, lean=0.4), Case("window", 5, turn=-0.8),
                                  Case("window", 5, normal=2, lean=-0.3, turn=0.2)])
def test_plane_error_is_the_error_at_the_worst_corner(case):
    corners = tm.measured_window(WIN, case).corners()
    assert tm.plane_error(case, WIN.width, WIN.height) == pytest.approx(1e3 * np.abs(plane_distance(WIN, corners)).max(), rel=1e-3)


def blade_ends(window, press_depth, labels):
    """Both ends of the rubber at the given ends of the lanes planned for `window`."""
    return np.array([w.position + side * BLADE_LENGTH / 2 * window.rotation[:, 0]
                     for lane in wipe_strokes(window, press_depth=press_depth) for w in lane if w.label in labels for side in (-1, 1)])


@pytest.mark.parametrize("normal, lean, turn", [(10, 0, 1), (-2, 0.3, 0), (1, -0.4, 0.7), (-3, 0.6, -0.5)])
def test_the_ruler_at_both_ends_of_the_rubber_finds_the_largest_error_the_blade_meets(normal, lean, turn):
    case = Case("window", 5, normal=normal, lean=lean, turn=turn)
    measured = tm.measured_window(WIN, case)
    # dry run 50 mm off, the arm stops at both ends of the first and the last lane: 4 corners, 2 readings each
    gaps = 1e3 * plane_distance(WIN, blade_ends(measured, -0.05, ("approach", "retract")))
    eight = np.abs(np.r_[gaps[:4], gaps[-4:]] - 50).max()
    met = np.abs(1e3 * plane_distance(WIN, blade_ends(measured, 0.005, ("press_start", "press_end"))) + 5).max()
    assert eight == pytest.approx(met, abs=0.05)
    assert 0.95 * tm.plane_error(case, WIN.width, WIN.height) < eight <= tm.plane_error(case, WIN.width, WIN.height) + 0.05


@pytest.mark.parametrize("kind", ["window", "board"])
def test_the_planner_sees_the_scene_where_the_window_was_measured(kind, tmp_path):
    paths = tm.make_scene(tmp_path, kind, yaw_deg=8, tilt_deg=-4, offset_y=0.1)
    true = Window.from_yaml(paths.window)
    measured = tm.measured_window(true, Case(kind, 5, normal=4, lean=1.0, turn=-2.0, right=10, up=-20))
    m, d = simlib.load_scene(tm.moveit_scene(paths.mjcf))
    before = d.geom("glass").xpos.copy()
    tm.move_window(m, d, true, measured)
    simlib.mujoco.mj_forward(m, d)
    base = d.body("link_base")
    centre = base.xmat.reshape(3, 3).T @ (d.site("glass_center").xpos - base.xpos)
    assert np.allclose(centre, measured.position, atol=1e-5) and np.linalg.norm(d.geom("glass").xpos - before) > 0.01
    # the surface is the side of the glass box towards the robot (its x axis is the normal, away from the robot)
    assert np.allclose(-base.xmat.reshape(3, 3).T @ d.geom("glass").xmat.reshape(3, 3)[:, 0], measured.normal, atol=1e-5)
    stand = stand_box(load_params(paths.surroundings)["stand_size"])
    assert np.allclose(m.geom("stand").size * 2, stand.size, atol=1e-4)
    assert np.allclose(d.geom("stand").xpos - base.xpos, stand.position, atol=1e-4)


@pytest.mark.parametrize("case, force, touching", [
    (Case("window", 5), (17, 22), 1),
    (Case("window", 1, normal=4), (17, 22), 1),      # only press + error counts
    (Case("window", 5, normal=5), (35, 42), 1),
    (Case("window", 4, normal=-6), (0, 0), 0),
    (Case("board", 2, stiffness=8000), (13, 21), 1),
])
def test_a_wipe_planned_on_the_wrong_surface(case, force, touching):
    r = tm.run(case, **SMALL)
    assert force[0] <= r.low <= r.mean <= r.peak <= force[1] and r.touching == touching and r.hits == ""
    assert r.shallowest == pytest.approx(case.press + case.normal, abs=0.01) == r.deepest


def test_a_blade_that_misses_the_glass_hits_the_frame(tmp_path):
    paths = tm.make_scene(tmp_path, **SMALL)
    true = Window.from_yaml(paths.window)
    measured = tm.measured_window(true, Case("window", 5, up=25))
    plan, hits = tm.plan_measured(paths.mjcf, true, measured, tm.ArmKinematics(simlib.TOOL_XML), 0.005)
    assert any("frame_top" in pair for pair in hits)     # seen with the shapes MoveIt has, in the true scene
    _, _, touched = tm.wipe(paths.mjcf, plan.lanes[0])
    assert any("frame_top" in pair for pair in touched)  # and in the physics


def test_a_turned_window_is_wiped_with_a_part_of_the_blade():
    # 2.5 deg over half the blade are 5.5 mm: at 1 mm press one end of it stays off the glass
    r = tm.run(Case("window", 1, turn=2.5), **SMALL)
    assert r.shallowest == pytest.approx(1 - 125 * np.sin(np.radians(2.5)), abs=0.1)
    assert r.deepest == pytest.approx(1 + 125 * np.sin(np.radians(2.5)), abs=0.1)
    assert 0.5 < r.reached < 0.7


def linear_runs(newton_per_mm, stiffness=tm.STIFFNESS):
    """Runs of a blade without any scatter."""
    runs = {}
    for press, e in product(tm.DEPTHS, tm.OFFSETS):
        x = max(press + e, 0)
        f = newton_per_mm * x
        runs[Case("window", press, normal=e, stiffness=stiffness)] = Result(f, f, f, x > 0, x > 0, x, x, "")
    return runs


def test_operator_table_keeps_the_force_between_contact_and_the_limit():
    rows = tm.operator_table(linear_runs(4.0))              # 35 N at 8.75 mm
    # 3 mm: not 5 mm, which has no millimetre to spare
    assert [r[:4] for r in rows[:4]] == [(0, 5, 20, 20), (1, 5, 16, 24), (2, 5, 12, 28), (3, 4, 4, 28)]
    assert [r[4] for r in rows[:5]] == [[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6], [3, 4, 5, 6], [4, 5], []]
    assert all(r[1] is None for r in rows[4:])


def test_scale_deflection_is_that_of_the_blade_spring():
    # 3 kg on 5000 N/m: 5.9 mm, and a little for the rubber and the arm
    assert 5.8 < tm.scale_deflection(5000) < 6.3


def test_rule_keeps_press_and_error_within_the_deflection():
    assert [tm.rule_press(7.5, e) for e in range(6)] == [6, 5.5, 4.5, 3.5, None, None]
    assert [tm.rule_press(3.8, e) for e in range(3)] == [2.5, 1.5, None]
    for d, e in product(np.arange(2, 13, 0.1), np.arange(0, 6, 0.1)):
        press = tm.rule_press(d, e)
        assert press is None or e < press <= 6 and press + e <= d - 1 + 1e-9


def test_rule_cases_use_up_the_error_and_the_reserve():
    found = tm.rule_cases({4000: 7.54})
    assert sorted(found) == [(4000, 0), (4000, 1), (4000, 2), (4000, 3)]
    closer, farther, turned, spent = found[4000, 2]
    assert (closer.press, closer.normal, farther.normal, spent.normal) == (4.5, 2, -2, 3)
    assert tm.plane_error(turned, *tm.make_size("window")) == pytest.approx(2, abs=0.01)


def test_depth_at_a_force():
    at = tm.by_true_depth(linear_runs(4.0))
    assert tm.depth_at(at, 35, "peak") == pytest.approx(8.75) and tm.depth_at(at, 100, "peak") == np.inf


def test_operator_table_refuses_a_stiff_blade_and_hits():
    assert [r[4] for r in tm.operator_table(linear_runs(8.0, 8000), 8000)[:3]] == [[1, 2, 3, 4], [2, 3], []]
    runs = linear_runs(4.0)
    runs[Case("window", 6, normal=1)] = Result(28, 28, 28, 1, 1, 7, 7, "frame_top+tool_rubber")
    assert tm.operator_table(runs)[2][4] == [3, 4]          # 7 mm behind the surface touches the frame

"""Lane planner (window_washer.lane_planner) without a scene: timing, coverage, choice of paths, use of is_valid.
The plans for the simulated window are checked in tests/system/test_lane_planner_sim.py."""
from types import SimpleNamespace

import numpy as np
import pytest
import simlib
from window_washer import lane_planner
from window_washer.kinematics import ArmKinematics
from window_washer.lane_planner import RAMP_TIME, PlanningError, _choose, _interpolate, coverage, plan_wipe, speed_profile
from window_washer.strokes import wipe_strokes
from window_washer.window import Window

WIN = Window.from_yaml(simlib.WINDOW_SIM)
ONE_LANE = Window(WIN.position, WIN.rotation, 0.29, 0.60)


@pytest.fixture(scope="module")
def arm():
    return ArmKinematics(simlib.TOOL_XML)


def plan(arm, window=ONE_LANE, is_valid=lambda q: True, press_depth=0.005, speed=0.04):
    return plan_wipe(window, is_valid, arm, press_depth, speed, simlib.WORK_Q)


def height(arm, q):
    """Height of the TCP above the centre of the window."""
    return arm.fk(q[None])[0][0, 2] - WIN.position[2]


@pytest.mark.parametrize("length, speed", [(0.96, 0.04), (0.025, 0.015), (0.005, 0.04)])
def test_speed_profile_is_smooth_and_constant_in_between(length, speed):
    t, s = speed_profile(length, speed)
    v, tm = np.diff(s) / np.diff(t), (t[1:] + t[:-1]) / 2
    assert t[0] == s[0] == 0 and s[-1] == pytest.approx(length) and np.all(np.diff(t) > 0) and np.all(v >= 0)
    assert v.max() <= speed * (1 + 1e-9)
    assert v[0] < 0.05 * speed and v[-1] < 0.05 * speed                   # from rest to rest
    assert np.abs(np.diff(v) / np.diff(tm)).max() < 1.01 * np.pi / 2 * speed / RAMP_TIME
    if length / speed > RAMP_TIME:
        assert np.allclose(v[(tm > RAMP_TIME * 1.1) & (tm < t[-1] - RAMP_TIME * 1.1)], speed)


def test_interpolated_joints_have_a_continuous_velocity():
    """Joint speeds that jump at every point of the 2 cm grid would shake the arm."""
    curve = lambda x: np.sin(3 * x[:, None] + np.arange(7))
    x = np.linspace(0, 1, 2001)
    q = _interpolate(curve(np.linspace(0, 1, 25)), x)
    assert np.abs(q - curve(x)).max() < 2e-3
    velocity = np.diff(q, axis=0) / np.diff(x)[:, None]
    assert np.abs(np.diff(velocity, axis=0)).max() < 0.02                 # of up to 3; linear pieces jump by 0.37


def test_coverage_counts_overlaps_once_and_the_margin_as_not_wiped():
    lane = lambda u, v_top=0.48, v_bottom=-0.48: SimpleNamespace(u=u, v_top=v_top, v_bottom=v_bottom)
    full = [lane(u) for u in (-0.255, -0.085, 0.085, 0.255)]
    assert coverage(WIN, full) == pytest.approx(0.76 * 0.96 / 0.8)
    assert coverage(WIN, [lane(0.0), lane(0.0)]) == pytest.approx(0.25 * 0.96 / 0.8)
    # lane 2 ends 0.2 m early: only the strip that no neighbour covers is lost
    assert coverage(WIN, [full[0], lane(-0.085, v_bottom=-0.28), *full[2:]]) == pytest.approx((0.76 * 0.96 - 0.09 * 0.2) / 0.8)


def test_choice_prefers_coverage_then_short_motion():
    def cand(n, start, end=None, cost=5.0):
        return SimpleNamespace(q=np.zeros((n, 7)), q_approach=np.full(7, start), cost=cost,
                               q_retract=np.full(7, start if end is None else end))
    lane = lambda *c: SimpleNamespace(nodes=np.zeros((49, 3)), step=0.02, candidates=list(c))
    near, far, short = cand(49, 0.1), cand(49, 2.0), cand(48, 0.0, cost=1.0)
    pick = lambda lanes, q_ref=0.0: [c for _, c in _choose(lanes, np.full(7, q_ref))]
    assert pick([lane(far, near, short)]) == [near]
    assert pick([lane(far, near)], q_ref=2.0) == [far]
    # the first lane is chosen with the second one in view, and a lane that cannot be reached is passed over
    ends_near_far = cand(49, 0.2, 1.9)
    assert pick([lane(near, ends_near_far)]) == [near]
    assert pick([lane(near, ends_near_far), lane(), lane(far)]) == [ends_near_far, far]
    assert pick([lane(), lane()]) == []


def test_only_the_valid_part_of_a_lane_is_wiped_and_the_rest_is_reported(arm):
    """An obstacle for everything below 9 cm under the centre."""
    checked = []

    def is_valid(q):
        checked.append(q)
        return height(arm, q) > -0.09
    p = plan(arm, is_valid=is_valid)
    lane, = p.lanes
    assert lane.v_top == pytest.approx(0.28) and lane.v_bottom == pytest.approx(-0.08)
    assert p.coverage == pytest.approx(0.25 * (lane.v_top - lane.v_bottom) / (0.29 * 0.60))
    assert len(p.notes) == 1 and "bottom" in p.notes[0] and f"{100 * (lane.v_bottom + 0.28):.0f} cm" in p.notes[0]
    assert np.shape(checked[0]) == (7,)


def test_a_lane_ends_where_the_arm_can_still_back_off(arm):
    """The lane itself is free, but below 9 cm under the centre there is no room to retract."""
    p = plan(arm, is_valid=lambda q: height(arm, q) > -0.09 or arm.fk(q[None])[0][0, 0] > WIN.position[0])
    assert p.lanes[0].v_bottom == pytest.approx(-0.08) and len(p.notes) == 1


def test_final_check_sees_what_lies_between_the_points_of_the_search(arm):
    """An obstacle 8 mm high between two points of the 2 cm search grid."""
    band = lambda q: not 0.006 < height(arm, q) < 0.014
    with pytest.raises(PlanningError):
        plan(arm, is_valid=band)


def test_final_path_is_checked_against_the_joint_limits(arm, monkeypatch):
    """timed_path on its own: the search already avoids most paths that break a limit."""
    lane, free = lane_planner._Lane(ONE_LANE, wipe_strokes(ONE_LANE)[0], 0.04), lambda q: True
    lane.search(arm, free, np.random.default_rng(0))
    c = lane.candidates[0]
    assert lane.timed_path(arm, free, c) is not None
    for limit in ("MAX_JOINT_SPEED", "MAX_JOINT_ACCEL"):                  # one at a time below what the path needs
        with monkeypatch.context() as patch:
            patch.setattr(lane_planner, limit, 0.05)
            assert lane.timed_path(arm, free, c) is None, limit
    joint = np.argmin((c.q - arm.lower).min(axis=0))
    lower = arm.lower.copy()
    lower[joint] = c.q[:, joint].min() - 0.05                             # the path stays inside, but only by 0.05 rad
    assert lane.timed_path(SimpleNamespace(lower=lower, upper=arm.upper, ik=arm.ik), free, c) is None


def test_nothing_reachable_is_an_error_that_says_where_the_window_is(arm):
    far = Window(WIN.position + [0.9, 0, 0], WIN.rotation, 0.8, 1.0)
    with pytest.raises(PlanningError, match="1.65 m from the arm axis"):
        plan(arm, far)
    with pytest.raises(PlanningError):
        plan(arm, is_valid=lambda q: False)


def test_impossible_input_raises_value_error(arm):
    with pytest.raises(ValueError, match="link_base"):
        plan(arm, Window(WIN.position, WIN.rotation, 0.8, 1.0, frame_id="camera"))
    for kwargs in (dict(speed=0.0), dict(speed=np.nan), dict(press_depth=np.nan),
                   dict(window=Window(WIN.position, WIN.rotation, 0.2, 1.0))):
        with pytest.raises(ValueError):
            plan(arm, **kwargs)


def test_the_same_window_gives_the_same_plan(arm):
    a, b = plan(arm), plan(arm)
    assert np.array_equal(a.lanes[0].q, b.lanes[0].q)


def test_a_window_lower_than_the_shortest_lane_is_wiped(arm):
    p = plan(arm, Window(WIN.position, WIN.rotation, 0.29, 0.10))
    assert p.lanes[0].v_top - p.lanes[0].v_bottom == pytest.approx(0.06) and p.notes == ()

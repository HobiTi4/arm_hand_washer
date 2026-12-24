"""Wiping stroke generator (window_washer.strokes): lanes cover the glass, poses face the glass, errors on bad input."""
import math

import generate
import numpy as np
import pytest
from simlib import WINDOW_SIM
from window_washer.strokes import BLADE_LENGTH, lane_offsets, wipe_strokes
from window_washer.window import Window, matrix_from_quat_xyzw


def tilted_window(width=1.3, height=0.7):
    """A window somewhere else, turned about all three axes."""
    R = matrix_from_quat_xyzw([0.2, -0.4, 0.1, 0.9])
    return Window(np.array([0.3, -0.6, 0.2]), R, width, height)


WINDOWS = [Window.from_yaml(WINDOW_SIM), tilted_window(), tilted_window(width=0.29, height=0.05)]


def local(win, p):
    """Point p (frame_id) -> window coordinates (u along the width, v along the height, w along the normal)."""
    return win.rotation.T @ (p - win.position)


def test_blade_length_matches_the_tool():
    assert BLADE_LENGTH == generate.TOOL["blade_length"]


@pytest.mark.parametrize("win", WINDOWS)
@pytest.mark.parametrize("overlap", [0.0, 0.03, 0.1])
def test_blade_sweeps_cover_the_glass_with_the_overlap(win, overlap):
    margin = 0.02
    strokes = wipe_strokes(win, overlap=overlap, edge_margin=margin)
    spans = sorted((local(win, s[1].position)[0] - BLADE_LENGTH / 2, local(win, s[1].position)[0] + BLADE_LENGTH / 2)
                   for s in strokes)
    assert spans[0][0] == pytest.approx(-win.width / 2 + margin)
    assert spans[-1][1] == pytest.approx(win.width / 2 - margin)
    for (_, right), (left, _) in zip(spans[:-1], spans[1:], strict=True):
        assert right - left >= overlap - 1e-9
    # evenly spread, and no more lanes than needed: one lane fewer could not keep the overlap
    centres = [(a + b) / 2 for a, b in spans]
    assert np.allclose(np.diff(centres, 2), 0)
    n = len(strokes)
    assert n == 1 or (n - 2) * (BLADE_LENGTH - overlap) < win.width - 2 * margin - BLADE_LENGTH


def test_scene_window_has_four_lanes():
    # 0.8 m glass - 2 x 0.02 margin - 0.25 blade = 0.51 m of travel for the lane centre, i.e. +-0.255. Lanes may be at
    # most 0.25 - 0.03 overlap = 0.22 m apart, so 0.51 m takes 3 steps of 0.17 m: 4 lanes
    u = lane_offsets(0.8)
    assert np.allclose(u, [-0.255, -0.085, 0.085, 0.255])


@pytest.mark.parametrize("win", WINDOWS)
def test_blade_in_contact_stays_inside_the_glass_minus_margins(win):
    margin = 0.02
    for stroke in wipe_strokes(win, edge_margin=margin, drag_deg=12.0):
        press = [w for w in stroke if w.in_contact]
        assert len(press) == 2
        for w in press:
            for s in np.linspace(-0.5, 0.5, 11):                # points along the rubber edge
                u, v, _ = local(win, w.position + s * BLADE_LENGTH * w.rotation[:, 0])
                assert abs(u) <= win.width / 2 - margin + 1e-9
                assert abs(v) <= win.height / 2 - margin + 1e-9
        top, bottom = (local(win, w.position) for w in press)
        assert top[1] == pytest.approx(win.height / 2 - margin)        # wiped top -> bottom, margin to margin
        assert bottom[1] == pytest.approx(-win.height / 2 + margin)
        assert top[0] == pytest.approx(bottom[0])


@pytest.mark.parametrize("win", WINDOWS)
def test_orientation_faces_the_glass_with_the_blade_along_the_width(win):
    for w in (w for s in wipe_strokes(win, drag_deg=0.0) for w in s):
        R = w.rotation
        assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)
        assert np.allclose(R[:, 2], -win.normal)                          # tcp z into the glass
        assert np.allclose(R[:, 0], -win.rotation[:, 0])                  # blade along the width (tcp x = -window x)
        assert np.allclose(R[:, 1], win.rotation[:, 1])                   # so tcp y is up


@pytest.mark.parametrize("drag", [-20.0, 15.0])
def test_drag_angle_tilts_the_blade_about_its_own_axis(drag):
    win = tilted_window()
    R0 = wipe_strokes(win, drag_deg=0.0)[0][1].rotation
    R = wipe_strokes(win, drag_deg=drag)[0][1].rotation
    assert np.allclose(R[:, 0], R0[:, 0])                                 # blade axis unchanged
    assert math.degrees(math.acos(np.clip(R[:, 2] @ R0[:, 2], -1, 1))) == pytest.approx(abs(drag))
    # positive drag tips tcp z towards the wiping direction (-window y): the rubber edge leads, the blade body follows
    assert np.sign(R[:, 2] @ -win.rotation[:, 1]) == np.sign(drag)


@pytest.mark.parametrize("win", WINDOWS)
def test_approach_and_retract_are_off_the_glass_along_the_normal(win):
    depth, dist = 0.007, 0.08
    for approach, start, end, retract in wipe_strokes(win, press_depth=depth, approach_dist=dist):
        assert local(win, approach.position)[2] == pytest.approx(dist)
        assert local(win, retract.position)[2] == pytest.approx(dist)
        assert np.allclose(approach.position - start.position, (dist + depth) * win.normal)
        assert np.allclose(retract.position - end.position, (dist + depth) * win.normal)
        assert local(win, start.position)[2] == pytest.approx(-depth)   # exactly press_depth behind the surface
        assert local(win, end.position)[2] == pytest.approx(-depth)


@pytest.mark.parametrize("win", WINDOWS)
@pytest.mark.parametrize("off", [0.01, 0.05])
def test_dry_run_stays_off_the_glass(win, off):
    """press_depth < 0: the whole stroke is in front of the glass, approach and retract never closer than the lane."""
    for stroke in wipe_strokes(win, press_depth=-off, approach_dist=0.02):
        gaps = [local(win, w.position)[2] for w in stroke]
        assert gaps == pytest.approx([max(off, 0.02), off, off, max(off, 0.02)])


def test_default_press_depth_is_5mm():
    win = WINDOWS[0]
    for w in (w for s in wipe_strokes(win) for w in s if w.in_contact):
        assert local(win, w.position)[2] == pytest.approx(-0.005)


@pytest.mark.parametrize("kwargs", [
    dict(width=0.28, height=1.0),                            # narrower than blade + 2 margins
    dict(width=0.8, height=0.04),                            # not taller than 2 margins
    dict(width=0.8, height=1.0, overlap=0.25),               # overlap as long as the blade
    dict(width=0.8, height=1.0, overlap=-0.01),
    dict(width=0.8, height=1.0, approach_dist=0.0),
    dict(width=0.8, height=1.0, blade_length=0.0),
    *(dict(width=0.8, height=1.0, **{name: math.nan})
      for name in ("press_depth", "approach_dist", "overlap", "edge_margin", "drag_deg")),
])
def test_impossible_input_raises(kwargs):
    win = Window(np.zeros(3), np.eye(3), kwargs.pop("width"), kwargs.pop("height"))
    with pytest.raises(ValueError):
        wipe_strokes(win, **kwargs)

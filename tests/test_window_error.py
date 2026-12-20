"""The known window error of the simulated window source (window_washer.window_error)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros_ws" / "src" / "window_washer"))
from window_washer.window import Window  # noqa: E402
from window_washer.window_error import apply_error, axis_angle_matrix  # noqa: E402

WINDOW_SIM = ROOT / "ros_ws" / "src" / "window_washer_description" / "config" / "window_sim.yaml"


@pytest.fixture
def win():
    return Window.from_yaml(WINDOW_SIM)


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def assert_rotation(R):
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)


def test_zero_error_is_identity(win):
    out = apply_error(win)
    assert out is not win
    assert np.array_equal(out.position, win.position) and np.allclose(out.rotation, win.rotation, atol=1e-15)
    assert (out.width, out.height, out.frame_id) == (win.width, win.height, win.frame_id)


def test_normal_offset_moves_the_centre_along_the_normal(win):
    out = apply_error(win, normal_offset=0.03)
    assert np.allclose(out.position - win.position, 0.03 * win.normal)
    assert np.allclose(out.rotation, win.rotation)
    # the sim window faces the arm (normal -x in link_base): +3 cm brings the glass closer to the arm
    assert out.position[0] == pytest.approx(win.position[0] - 0.03)


def test_in_plane_offsets(win):
    out = apply_error(win, offset_x=0.02, offset_y=-0.05)
    d = out.position - win.position
    assert d @ win.rotation[:, 0] == pytest.approx(0.02)
    assert d @ win.rotation[:, 1] == pytest.approx(-0.05)
    assert d @ win.normal == pytest.approx(0.0, abs=1e-15)
    assert np.allclose(out.rotation, win.rotation)
    assert (out.width, out.height) == (win.width, win.height)


@pytest.mark.parametrize("tilt_axis_deg", [0.0, 90.0, 30.0, -135.0])
@pytest.mark.parametrize("tilt_deg", [5.0, -2.0, 0.5])
def test_tilt_rotates_the_normal_by_the_angle_about_the_in_plane_axis(win, tilt_deg, tilt_axis_deg):
    out = apply_error(win, tilt_deg=tilt_deg, tilt_axis_deg=tilt_axis_deg)
    phi = np.radians(tilt_axis_deg)
    axis = np.cos(phi) * win.rotation[:, 0] + np.sin(phi) * win.rotation[:, 1]
    assert_rotation(out.rotation)
    assert angle_deg(out.normal, win.normal) == pytest.approx(abs(tilt_deg))
    # the axis is fixed, the normal turns in the plane perpendicular to it, with the sign of tilt_deg
    assert np.allclose(out.rotation.T @ axis, win.rotation.T @ axis)
    assert out.normal @ axis == pytest.approx(0.0, abs=1e-12)
    assert np.sign(np.cross(win.normal, out.normal) @ axis) == np.sign(tilt_deg)
    # about the centre: the centre stays, the corners move
    assert np.array_equal(out.position, win.position)
    assert np.allclose(out.corners().mean(axis=0), win.position)


def test_tilt_about_window_x_keeps_x_and_tilts_y(win):
    out = apply_error(win, tilt_deg=10.0)
    assert np.allclose(out.rotation[:, 0], win.rotation[:, 0])
    assert angle_deg(out.rotation[:, 1], win.rotation[:, 1]) == pytest.approx(10.0)


def test_combined_errors(win):
    out = apply_error(win, normal_offset=0.01, offset_x=-0.02, offset_y=0.03, tilt_deg=3.0, tilt_axis_deg=45.0)
    R = win.rotation
    assert np.allclose(R.T @ (out.position - win.position), [-0.02, 0.03, 0.01])
    assert angle_deg(out.normal, win.normal) == pytest.approx(3.0)
    assert_rotation(out.rotation)
    assert (out.width, out.height, out.frame_id) == (win.width, win.height, win.frame_id)


def test_axis_angle_matrix():
    assert np.allclose(axis_angle_matrix([0, 0, 2], np.pi / 2), [[0, -1, 0], [1, 0, 0], [0, 0, 1]])

"""The window model (window_washer.window) and the scene's ground-truth window in config/window_sim.yaml."""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros_ws" / "src" / "window_washer"))
from window_washer.window import Window, matrix_from_quat_xyzw, quat_xyzw_from_matrix  # noqa: E402

WINDOW_SIM = ROOT / "ros_ws" / "src" / "window_washer_description" / "config" / "window_sim.yaml"
SCENE_XML = ROOT / "sim" / "xarm7_window_head" / "mjcf" / "scene_window.xml"


@pytest.fixture(scope="module")
def scene():
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_window_sim_matches_the_glass_in_the_scene(scene):
    m, d = scene
    win = Window.from_yaml(WINDOW_SIM)
    assert win.frame_id == "link_base"
    base = d.body("link_base")
    R_base = base.xmat.reshape(3, 3)
    g = m.geom("glass").id
    centre, half = d.geom_xpos[g], m.geom_size[g]            # glass box: thin along world x
    surface = centre - np.array([half[0], 0, 0])             # the face towards the robot
    # window pose in the world
    p_world = base.xpos + R_base @ win.position
    assert np.allclose(p_world, surface, atol=1e-4)
    assert (win.width, win.height) == pytest.approx((2 * half[1], 2 * half[2]))
    # normal points from the glass towards the arm base, y is up
    n_world = R_base @ win.normal
    assert n_world @ (base.xpos - p_world) > 0
    assert np.allclose(R_base @ win.rotation[:, 1], [0, 0, 1])
    # the corners lie on the glass face, on its edges
    for c in win.corners():
        cw = base.xpos + R_base @ c
        assert cw[0] == pytest.approx(surface[0], abs=1e-4)
        assert abs(cw[1] - centre[1]) == pytest.approx(half[1], abs=1e-4)
        assert abs(cw[2] - centre[2]) == pytest.approx(half[2], abs=1e-4)


def test_rotation_is_right_handed():
    R = Window.from_yaml(WINDOW_SIM).rotation
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)


def test_to_frame_and_corners():
    win = Window(np.array([1.0, 2.0, 3.0]), np.eye(3), 0.8, 0.6)
    assert np.allclose(win.to_frame(0.1, -0.2), [1.1, 1.8, 3.0])
    assert win.to_frame(np.zeros((4, 5)), 0.0).shape == (4, 5, 3)
    assert np.allclose(win.corners(), [[1.4, 1.7, 3], [0.6, 1.7, 3], [0.6, 2.3, 3], [1.4, 2.3, 3]])


@pytest.mark.parametrize("axis, angle", [((0, 0, 1), 0.0), ((1, 2, 3), 0.7), ((0, 1, 0), np.pi), ((1, 1, 0), np.pi),
                                         ((0.3, -0.5, 0.8), 3.0)])
def test_quaternion_round_trip(axis, angle):
    a = np.array(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    q = quat_xyzw_from_matrix(R)
    assert np.linalg.norm(q) == pytest.approx(1.0)
    assert np.allclose(matrix_from_quat_xyzw(q), R, atol=1e-9)

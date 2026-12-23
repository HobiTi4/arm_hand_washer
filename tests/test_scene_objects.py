"""Collision boxes of window_washer.scene_objects against the MuJoCo scene (config/scene_sim.yaml + window_sim.yaml)."""
import numpy as np
import pytest
import simlib
from simlib import CONFIG
from window_washer.scene_objects import PRESS_LIMIT, load_params, stand_box, window_boxes
from window_washer.strokes import wipe_strokes
from window_washer.window import Window

# computed box -> MJCF geom (the MJCF's frame_left is at world +y, i.e. window -x)
GEOMS = {"window_frame_top": "frame_top", "window_frame_bottom": "frame_bottom", "window_frame_pos_x": "frame_right",
         "window_frame_neg_x": "frame_left", "window_sill": "sill", "window_glass": "glass", "stand": "stand"}


@pytest.fixture(scope="module")
def scene():
    m, d = simlib.load_scene()
    return m, d


def boxes():
    p = load_params(CONFIG / "scene_sim.yaml")
    stand = stand_box(p.pop("stand_size"))
    bs = window_boxes(Window.from_yaml(CONFIG / "window_sim.yaml"), **p) + [stand]
    return [b for b in bs if b.name != "window_glass_limit"]        # only a limit for the tool, not a real object


def world_corners(box, d):
    base = d.body("link_base")
    return np.sort(box.corners() @ base.xmat.reshape(3, 3).T + base.xpos, axis=0)


def geom_corners(m, d, name):
    g = m.geom(name).id
    R, half = d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    signs = np.array([[1 if i & b else -1 for b in (1, 2, 4)] for i in range(8)])
    return np.sort(d.geom_xpos[g] + (signs * half) @ R.T, axis=0)


def test_boxes_coincide_with_the_scene_geoms(scene):
    m, d = scene
    bs = boxes()
    assert sorted(b.name for b in bs) == sorted(GEOMS)
    for b in bs:
        assert np.allclose(world_corners(b, d), geom_corners(m, d, GEOMS[b.name]), atol=1e-3), b.name
        assert b.frame_id == "link_base"


def test_rotated_window_moves_the_boxes_rigidly():
    p = load_params(CONFIG / "scene_sim.yaml")
    p.pop("stand_size")
    win = Window.from_yaml(CONFIG / "window_sim.yaml")
    a = np.array([0.3, -1.0, 0.5]) / np.linalg.norm([0.3, -1.0, 0.5])
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    Q = np.eye(3) + np.sin(0.6) * K + (1 - np.cos(0.6)) * K @ K   # rotation about the link_base origin
    t = np.array([0.1, -0.2, 0.05])
    moved = Window(Q @ win.position + t, Q @ win.rotation, win.width, win.height, "camera_link")   # not the default frame_id
    for b0, b1 in zip(window_boxes(win, **p), window_boxes(moved, **p), strict=True):
        assert b0.name == b1.name and np.allclose(b0.size, b1.size)
        assert b1.frame_id == "camera_link"
        assert np.allclose(b1.position, Q @ b0.position + t) and np.allclose(b1.rotation, Q @ b0.rotation)
        assert np.allclose(b1.corners(), b0.corners() @ Q.T + t)


def test_frame_lip_sticks_out_towards_the_robot_and_glass_is_behind():
    win = Window(np.zeros(3), np.eye(3), 0.8, 1.0)
    bs = {b.name: b for b in window_boxes(win, 0.05, 0.06, 0.015, 0.24, 0.03, 0.05, 0.006)}
    assert bs["window_frame_top"].corners()[:, 2].max() == pytest.approx(0.015)
    assert bs["window_glass"].corners()[:, 2].max() == pytest.approx(0.0)
    # the tool may touch the glass; the second box stops it right behind the deepest press
    limit = bs["window_glass_limit"]
    assert limit.corners()[:, 2].max() == pytest.approx(-PRESS_LIMIT)
    assert np.allclose(limit.size, bs["window_glass"].size)
    assert min(w.position[2] for s in wipe_strokes(win) for w in s) > -PRESS_LIMIT
    assert not any("glass" in b.name for b in window_boxes(win, 0.05, 0.06, 0.015, 0.24, 0.03, 0.05, 0.0))

"""Collision boxes of window_washer.scene_objects against the MuJoCo scenes: the generated window and board, and scenes of
make_scene with another size, place and stand."""
import re
import subprocess
import sys

import mujoco
import numpy as np
import pytest
import simlib
from make_scene import __file__ as make_scene_file, make_scene
from simlib import CONFIG
from window_washer.scene_objects import PRESS_LIMIT, STAND_MARGIN, floor_box, load_params, stand_box, window_boxes
from window_washer.strokes import wipe_strokes
from window_washer.window import Window

# computed box -> MJCF geom (the MJCF's frame_left is at world +y, i.e. window -x)
WINDOW_GEOMS = {"window_frame_top": "frame_top", "window_frame_bottom": "frame_bottom", "window_frame_pos_x": "frame_right",
                "window_frame_neg_x": "frame_left", "window_sill": "sill", "window_glass": "glass"}
BOARD_GEOMS = {"window_frame_top": "board_frame_top", "window_frame_bottom": "board_frame_bottom",
               "window_frame_pos_x": "board_frame_right", "window_frame_neg_x": "board_frame_left",
               "window_tray": "board_frame_tray", "window_wall": "wall", "window_glass": "glass"}
MOVED = dict(distance=0.82, width=0.9, height=0.63, center_height=0.31, offset_y=0.17, yaw_deg=11, tilt_deg=-7, stand_height=0.62)
SCENES = {   # name -> (kind, make_scene arguments, or None = the generated files)
    "window": ("window", None), "board": ("board", None),
    "window_moved": ("window", MOVED), "board_moved": ("board", dict(MOVED, offset_y=-0.2, yaw_deg=-13, tilt_deg=6)),
}


@pytest.fixture(scope="module", params=SCENES)
def scene(request, tmp_path_factory):
    """(kind, m, d, window, window_boxes arguments, stand size) of one scene, from its three files."""
    kind, args = SCENES[request.param]
    if args is None:
        paths = (simlib.SIM / "mjcf" / f"scene_{kind}.xml", CONFIG / f"{kind}_sim.yaml",
                 CONFIG / ("board_scene.yaml" if kind == "board" else "scene_sim.yaml"))
    else:
        paths = make_scene(tmp_path_factory.mktemp("scene"), kind, **args)
    params = load_params(paths[2])
    stand_size = params.pop("stand_size")
    return kind, *simlib.load_scene(paths[0]), Window.from_yaml(paths[1]), params, stand_size


def world_corners(box, d):
    base = d.body("link_base")
    return box.corners() @ base.xmat.reshape(3, 3).T + base.xpos


def geom_corners(m, d, name):
    g = m.geom(name).id
    signs = np.array([[1 if i & b else -1 for b in (1, 2, 4)] for i in range(8)])
    return d.geom_xpos[g] + (signs * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T


def test_boxes_coincide_with_the_scene_geoms(scene):
    kind, m, d, window, params, stand_size = scene
    boxes = {b.name: b for b in window_boxes(window, **params)}
    geoms = BOARD_GEOMS if kind == "board" else WINDOW_GEOMS
    for name, geom in geoms.items():
        a, b = world_corners(boxes[name], d), geom_corners(m, d, geom)
        gap = np.linalg.norm(a[:, None] - b[None], axis=2)         # the axes of a box and its geom are not the same ones
        assert gap.min(axis=1).max() < 1e-4 and gap.min(axis=0).max() < 1e-4, (name, gap.min(axis=1))
        assert boxes[name].frame_id == "link_base"
    # every obstacle of the scene has a box; the only boxes without one: the limit behind the glass, the wall around a window
    world = {m.geom(g).name for g in range(m.ngeom) if m.geom_bodyid[g] in (0, m.body("window").id)}
    assert world == {*geoms.values(), "stand", "floor"}
    extra = boxes.keys() - geoms.keys()
    assert extra - {"window_glass_limit"} == ({f"window_wall_{s}" for s in ("top", "bottom", "pos_x", "neg_x")}
                                              if kind == "window" else set())
    floor = world_corners(floor_box(stand_size), d)
    assert floor[:, 2].max() == pytest.approx(d.geom("floor").xpos[2], abs=1e-9)


def test_stand_box_is_the_stand_with_a_margin_on_the_sides_and_on_top(scene):
    """The lanes end where the wrist meets this box: without the margin 2 mm from the real stand."""
    _, m, d, _, _, stand_size = scene
    box, real = world_corners(stand_box(stand_size), d), geom_corners(m, d, "stand")
    assert STAND_MARGIN >= 0.01
    assert np.allclose(box.max(axis=0) - real.max(axis=0), STAND_MARGIN, atol=1e-4)
    assert np.allclose(real.min(axis=0) - box.min(axis=0), [STAND_MARGIN, STAND_MARGIN, 0], atol=1e-4)


def test_ground_truth_is_the_face_of_the_glass(scene):
    kind, m, d, window, *_ = scene
    base = d.body("link_base")
    assert window.kind == kind and np.array_equal(base.xmat, np.eye(3).ravel())
    corners = window.corners() + base.xpos
    glass = geom_corners(m, d, "glass")
    assert np.linalg.norm(corners[:, None] - glass[None], axis=2).min(axis=1).max() < 1e-4
    assert np.allclose(d.site("glass_center").xpos, window.position + base.xpos, atol=1e-4)
    # the face towards the robot, not the back one; x to the right and y up as seen from the robot
    assert (d.geom("glass").xpos - corners.mean(axis=0)) @ window.normal < 0 < -window.position @ window.normal
    assert window.rotation[1, 0] < -0.9 and window.rotation[2, 1] > 0.9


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


def test_wall_leaves_the_opening_of_the_window_free_and_covers_the_rest():
    """Nothing may pass beside the frame, however far the arm reaches: from the back of the frame to the face of the wall,
    which is at the front of the sill by default. Inside the recess the wall takes no room."""
    win = Window(np.zeros(3), np.eye(3), 0.8, 1.0)
    params = load_params(CONFIG / "scene_sim.yaml")
    params.pop("stand_size")

    def inside_wall(points, **kw):
        walls = [b for b in window_boxes(win, **{**params, **kw}) if b.name.startswith("window_wall")]
        return np.any([np.all(np.abs(points - b.position) < b.size / 2, axis=1) for b in walls], axis=0)

    u, v = np.random.default_rng(0).uniform([-2.4, -2.5], [2.4, 2.5], (5000, 2)).T
    beside = (np.abs(u) > 0.45) | (np.abs(v) > 0.55)
    at = lambda z: np.column_stack([u, v, np.full(u.shape, z)])
    frame_back = params["frame_lip"] - params["frame_depth"]
    for lip, front in (None, frame_back + params["sill_depth"]), (0.0, 0.0), (0.015, 0.015), (0.15, 0.15), (0.25, 0.25), (20, 20):
        for z in np.linspace(frame_back + 1e-6, front - 1e-6, 12):
            assert np.array_equal(inside_wall(at(z), wall_lip=lip), beside), (lip, z)
        assert not inside_wall(at(front + 1e-6), wall_lip=lip).any()
    # a board: solid wall behind all of it, further back than the blade may press
    params = load_params(CONFIG / "board_scene.yaml")
    params.pop("stand_size")
    assert inside_wall(at(-0.02)).all() and not inside_wall(at(-PRESS_LIMIT)).any()


def test_generated_board_is_an_opaque_surface_that_can_be_pressed():
    m, d = simlib.load_scene(simlib.SIM / "mjcf" / "scene_board.xml")
    assert m.geom("glass").rgba[3] == 1.0 and "sill" not in {m.geom(g).name for g in range(m.ngeom)}
    d.qpos[:7] = simlib.WORK_Q                      # the blade on the surface, as in scene_window.xml
    mujoco.mj_forward(m, d)
    assert {tuple(sorted((m.geom(c.geom1).name, m.geom(c.geom2).name))) for c in d.contact} == {("glass", "tool_rubber")}


def test_make_scene_defaults_are_the_generated_scenes(tmp_path):
    for kind in ("window", "board"):
        paths = make_scene(tmp_path / kind, kind)
        generated = simlib.SIM / "mjcf" / f"scene_{kind}.xml"
        text = [re.sub('meshdir="[^"]*"', "", open(p).read()) for p in (paths.mjcf, generated)]
        assert text[0] == text[1]


def test_the_command_does_not_overwrite_what_was_typed_in(tmp_path):
    def run(*args):
        return subprocess.run([sys.executable, make_scene_file, tmp_path / "scene", "--kind", "board", *args], capture_output=True, text=True)
    assert run("--stand-height", "0.9").returncode == 0
    file = tmp_path / "scene" / "surroundings.yaml"
    file.write_text(file.read_text().replace("depth: 0.0950", "depth: 0.1200"))
    before = {p.name: p.read_text() for p in file.parent.iterdir()}
    refused = run("--stand-height", "0.8")
    assert refused.returncode != 0 and "--overwrite" in refused.stderr
    assert {p.name: p.read_text() for p in file.parent.iterdir()} == before             # not one of the three files changed
    assert run("--stand-height", "0.8", "--overwrite").returncode == 0 and "depth: 0.0950" in file.read_text()


def test_make_scene_places_the_surface_as_asked(tmp_path):
    """Signs and origin as in window_manual: left (seen from the robot) = +y; yaw > 0 brings the left edge closer, tilt > 0
    the top edge."""
    def corners(**kw):
        w = Window.from_yaml(make_scene(tmp_path, "board", distance=0.8, width=0.6, height=0.5, center_height=0.3, **kw).window)
        return w.corners()                          # bottom right, bottom left, top left, top right

    assert np.allclose(corners(offset_y=0.1, stand_height=0.7), [[0.8, -0.2, 0.05], [0.8, 0.4, 0.05], [0.8, 0.4, 0.55], [0.8, -0.2, 0.55]])
    near, far = 0.8 - 0.3 * np.sin(np.radians(10)), 0.8 + 0.3 * np.sin(np.radians(10))
    assert np.allclose(corners(yaw_deg=10)[:, 0], [far, near, near, far], atol=1e-5)
    near, far = 0.8 - 0.25 * np.sin(np.radians(10)), 0.8 + 0.25 * np.sin(np.radians(10))
    assert np.allclose(corners(tilt_deg=10)[:, 0], [far, far, near, near], atol=1e-5)


def test_make_scene_means_the_same_as_the_manual_measurements(tmp_path):
    """The numbers an operator types into window_manual give the same window as make_scene."""
    window_filter = pytest.importorskip("window_washer.window_filter", reason="window_manual (PR #20) is not merged yet")
    size_and_place = dict(distance=0.82, width=0.9, height=0.63, center_height=0.31, yaw_deg=11, tilt_deg=-7)
    scene = Window.from_yaml(make_scene(tmp_path, "board", offset_y=0.17, stand_height=0.62, **size_and_place).window)
    manual = window_filter.window_from_measurements("board", offset_left=0.17, **size_and_place)
    assert (scene.kind, scene.width, scene.height, scene.frame_id) == (manual.kind, manual.width, manual.height, manual.frame_id)
    assert np.allclose(scene.corners(), manual.corners(), atol=1e-5) and np.allclose(scene.rotation, manual.rotation, atol=1e-5)


@pytest.mark.parametrize("bad", [dict(kind="door"), dict(width=0), dict(distance=float("nan")), dict(yaw_deg=100),
                                 dict(stand_height=0.0), dict(stand_height=0.1)])
def test_make_scene_rejects_impossible_scenes(tmp_path, bad):
    with pytest.raises(ValueError):
        make_scene(tmp_path / "scene", **bad)
    assert not (tmp_path / "scene").exists()

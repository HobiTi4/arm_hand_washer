"""Synthetic segmentation data and the simulated D435i (cv/synth.py). Rendered in processes of their own: MuJoCo allows one
renderer per process."""
import csv
import ctypes.util
import os
import subprocess
import sys

import classes
import generate
import numpy as np
import pytest
import simlib
from conftest import ROOT
from PIL import Image

pytestmark = pytest.mark.skipif(ctypes.util.find_library("EGL") is None, reason="no EGL to render with")
ENV = {**os.environ, "MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1", "PYTHONPATH": os.pathsep.join(sys.path)}

SCENE = """
import sys, mujoco, numpy as np, synth
spec = mujoco.MjSpec.from_file(sys.argv[1])
if sys.argv[3] == "board":                            # as in scene_board.xml: an opaque "glass" in a board frame
    for g in spec.geoms:
        if g.name.startswith("frame_"):
            g.name = "board_" + g.name
    spec.geom("glass").rgba[3] = 1
# a camera 1.2 m in front of the glass, off centre and turned; a box 0.5 m behind the left half of the glass
s = synth.generate.SCENE
z = s["glass_bottom"] + s["glass_h"] / 2
R = synth.generate.rpy2R(0.1, 0.15, -0.1) @ np.column_stack([[0, -1, 0], [0, 0, 1], [-1.0, 0, 0]])
spec.worldbody.add_camera(name="colour", pos=[s["glass_x"] - 1.2, 0.1, z], quat=synth.generate.R2quat(R))
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 1, 2], pos=[s["glass_x"] + 0.55, 1, z])
for g in spec.geoms:                                  # only the window: the arm would stand in the way
    if g.parent.name.startswith(("link", "tool", "blade", "camera")):
        g.rgba[3] = 0
m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
before = m.geom_group.copy()
rgb, depth, label = synth.render_rgbd(m, d, "colour", 640, 360)
assert (m.geom_group == before).all()
np.savez(sys.argv[2], rgb=rgb, depth=depth, label=label, K=synth.colour_intrinsics(640, 360), p=d.cam("colour").xpos, R=d.cam("colour").xmat)
"""


def render_scene(tmp_path, kind):
    """The scene as a window or a board -> label, depth, points in the world frame, pixels next to another class."""
    subprocess.run([sys.executable, "-c", SCENE, simlib.SCENE_XML, tmp_path / "o.npz", kind], check=True, env=ENV, timeout=60)
    o = np.load(tmp_path / "o.npz")
    depth, label, (fx, fy, cx, cy) = o["depth"], o["label"], o["K"]
    assert o["rgb"].shape == (360, 640, 3) and depth.shape == label.shape == (360, 640)
    # x right, y down, z forward -> MuJoCo camera x right, y up, z back; the centre of the first pixel is (0, 0)
    v, u = np.mgrid[:360, :640]
    pts = np.stack([(u - cx) / fx * depth, -(v - cy) / fy * depth, -depth], -1) @ o["R"].reshape(3, 3).T + o["p"]
    edge = np.zeros_like(label, bool)                 # they mix two surfaces
    edge[1:-1, 1:-1] = np.any([label[1:-1, 1:-1] != np.roll(label, k, a)[1:-1, 1:-1] for k in (1, -1) for a in (0, 1)], axis=0)
    return label, depth, pts, edge


def test_a_board_scene_gives_board_labels_and_depth(tmp_path):
    label, depth, pts, edge = render_scene(tmp_path, "board")
    assert set(np.unique(label)) == {classes.BACKGROUND, classes.BOARD_FRAME, classes.BOARD_SURFACE}
    surface = (label == classes.BOARD_SURFACE) & ~edge
    assert surface.sum() > 20000 and np.abs(pts[surface][:, 0] - generate.SCENE["glass_x"]).max() < 0.002
    front = np.abs(pts[..., 0] - (generate.SCENE["glass_x"] - generate.SCENE["frame_lip"])) < 0.002
    frame = (label == classes.BOARD_FRAME) & ~edge
    assert (frame & front).sum() > 0.6 * frame.sum() > 1000


def test_render_rgbd_sees_the_frame_but_not_the_glass(tmp_path):
    label, depth, pts, edge = render_scene(tmp_path, "window")
    s = generate.SCENE
    frame = (label == classes.WINDOW_FRAME) & ~edge
    front = frame & (np.abs(pts[..., 0] - (s["glass_x"] - s["frame_lip"])) < 0.002)
    assert front.sum() > 0.6 * frame.sum() > 1000     # the rest are the sides of the bars
    half_w, top = s["glass_w"] / 2, s["glass_bottom"] + s["glass_h"]
    outer = pts[front]
    assert np.abs(outer[:, 1]).max() == pytest.approx(half_w + s["frame_w"], abs=0.005)
    # the middle between the left and the right bar, median over the rows: half a pixel would be 1.3 mm
    y = np.where(front, pts[..., 1], np.nan)[front.any(1)]
    middle = (np.nanmin(y, 1) + np.nanmax(y, 1)) / 2
    both = np.nanmax(y, 1) - np.nanmin(y, 1) > 2 * half_w
    assert both.sum() > 200 and abs(np.median(middle[both])) < 0.0005
    assert np.abs(outer[:, 1]).min() < half_w and outer[:, 2].max() < top + s["frame_w"] + 0.005

    glass = (label == classes.WINDOW_GLASS) & ~edge
    assert glass.sum() > 20000
    behind = glass & (depth > 0)
    assert 0.2 < behind.sum() / glass.sum() < 0.8     # the box behind one half, nothing within range behind the other
    x = pts[behind][:, 0] - s["glass_x"]
    assert (np.abs(x - 0.5) < 0.005).mean() > 0.9     # the front of that box; the rest are the sides of the bars behind the glass
    assert (np.abs(x) < 0.007).mean() < 0.01          # nothing on the glass itself


def border_step(grey, label):
    """Mean brightness step across the borders of the label image."""
    borders = label[:, 2:-1] != label[:, 1:-2]        # between columns k + 1 and k + 2; blurred, so compare k with k + 3
    return np.abs(grey[:, 3:] - grey[:, :-3])[borders]


@pytest.mark.parametrize("arm", [(), ("--arm",)], ids=["rooms", "arm"])
def test_dataset_files_and_resuming(tmp_path, arm):
    def run(n):
        subprocess.run([sys.executable, ROOT / "cv" / "synth.py", "--split", "test", "--n", str(n), "--workers", "2", "--out", tmp_path, *arm],
                       check=True, env=ENV, timeout=120)
        return list(csv.DictReader((tmp_path / "test" / "index.csv").open()))

    run(4)
    first = tmp_path / "test" / "images" / "2000000.jpg"
    written = first.stat().st_mtime_ns
    rows = run(6)
    assert [r["name"] for r in rows] == [f"200000{k}" for k in range(6)]
    assert first.stat().st_mtime_ns == written        # the second run only added the missing pictures
    steps = {"true": [], "mirrored": [], "3 px off": []}
    for r in rows:
        rgb = Image.open(tmp_path / "test" / "images" / f"{r['name']}.jpg")
        label = np.asarray(Image.open(tmp_path / "test" / "labels" / f"{r['name']}.png"))
        assert rgb.size == (classes.WIDTH, classes.HEIGHT) and label.shape == (classes.HEIGHT, classes.WIDTH)
        assert label.max() <= classes.BOARD_SURFACE
        assert np.isin(label, (1, 2)).mean() == pytest.approx(float(r["window"]), abs=1e-3)
        assert np.isin(label, (3, 4)).mean() == pytest.approx(float(r["board"]), abs=1e-3)
        assert r["kind"] in ("window", "both") or not np.isin(label, (1, 2)).any()
        assert r["kind"] in ("board", "both") or not np.isin(label, (3, 4)).any()
        grey = np.asarray(rgb.convert("L"), float)
        for name, moved in (("true", label), ("mirrored", label[:, ::-1]), ("3 px off", np.roll(label, 3, 1))):
            steps[name].append(border_step(grey, moved))
    steps = {name: np.concatenate(s).mean() for name, s in steps.items()}
    print(steps)
    assert steps["true"] > 1.5 * max(steps["mirrored"], steps["3 px off"]), steps     # the labels lie on the picture's edges

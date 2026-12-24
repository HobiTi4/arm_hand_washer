"""The view poses of config/poc.yaml with the simulated D435i: together they show the whole surface, and its pose is precise.
Rendered in processes of their own (one renderer each)."""
import ctypes.util
import multiprocessing

import pytest
from perception_error import compare, observe, outside

pytestmark = pytest.mark.skipif(ctypes.util.find_library("EGL") is None, reason="no EGL to render with")

SCENES = {
    "the generated window": dict(kind="window"),
    "the generated board": dict(kind="board"),
    "large, close, high": dict(kind="window", distance=0.6, width=1.2, height=1.2, center_height=0.6),
    "large, far, low": dict(kind="board", distance=0.9, width=1.2, height=1.2, center_height=0.3),
    "turned": dict(kind="window", distance=0.75, width=0.6, height=0.9, offset_y=0.1, yaw_deg=-10, tilt_deg=3),
}


def look(job):
    name, pitch_deg = job
    return observe(SCENES[name], pitch_deg=pitch_deg)


@pytest.fixture(scope="module")
def observed():
    """{(name of the scene, pitch of the camera on its mount [deg]): result of observe}"""
    jobs = [*((name, 0.0) for name in SCENES), ("the generated window", -0.5), ("the generated board", 0.5)]
    with multiprocessing.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        return dict(zip(jobs, pool.map(look, jobs, chunksize=1), strict=True))


@pytest.mark.parametrize("name", SCENES)
def test_the_view_poses_show_the_whole_surface(observed, name):
    true, seen = observed[name, 0.0]
    window, text = seen[-1][2]
    assert window is not None, text
    assert window.kind == SCENES[name]["kind"]
    normal, along, angle, width, height = compare(window, true)
    assert normal < 0.6 and angle < 0.06                        # [mm], [deg] with the random noise of the depth
    assert along < 0.9 and min(width, height) > -4 and outside(window, true) < 0.3     # the edges end just inside the true ones


def test_one_view_is_not_enough(observed):
    _, seen = observed["large, close, high", 0.0]
    window, text = seen[0][2]
    assert window is None and "edge of the window not seen yet" in text


@pytest.mark.parametrize("job", [("the generated window", -0.5), ("the generated board", 0.5)])
def test_a_tilted_camera_mount_is_noticed(observed, job):
    window, text = observed[job][1][-1][2]
    assert window is None and "the views disagree by" in text

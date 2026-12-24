"""view_poses of config/poc.yaml: reachable, free of collisions and off the closest surface, also on the way from home_q, between them
and back.
What the camera sees from them: tests/system/test_perception_sim.py."""
import generate
import numpy as np
import pytest
import simlib
import yaml
from conftest import ROOT
from make_scene import make_scene

POC = yaml.safe_load((ROOT / "ros_ws/src/window_washer/config/poc.yaml").read_text())["/**"]["ros__parameters"]
POSES = np.reshape(POC["view_poses"], (-1, 7))
TOUR = np.vstack([POC["home_q"], POSES, POC["home_q"]])
OFF_SURFACE = 0.05


def test_joint_angles():
    assert 2 <= len(POSES) <= 5
    m, _ = simlib.load_scene()
    low, high = np.maximum(m.jnt_range[:7], -np.pi)[:, 0], np.minimum(m.jnt_range[:7], np.pi)[:, 1]
    assert (POSES > low + 0.1).all() and (POSES < high - 0.1).all()
    assert np.abs(np.diff(TOUR, axis=0)).max() < 1.5           # short moves


@pytest.mark.parametrize("kind, height, center_height", [("window", 1.2, 0.45), ("window", 0.6, 0.45), ("board", 1.2, 0.45)])
def test_poses_and_moves_are_free(tmp_path, kind, height, center_height):
    m, d = simlib.load_scene(make_scene(tmp_path, kind, distance=0.6, width=1.2, height=height, center_height=center_height).mjcf,
                             self_collisions=True)
    for name in ("glass", *(m.geom(i).name for i in range(m.ngeom) if "frame_" in m.geom(i).name)):
        m.geom_margin[m.geom(name).id] = OFF_SURFACE            # closer than this counts as a contact
    for q in (a + s * (b - a) for a, b in zip(TOUR[:-1], TOUR[1:], strict=True) for s in np.linspace(0, 1, 15)):
        assert not simlib.contacts(m, d, q), q.round(2)


def test_views_stay_behind_any_wall_moveit_may_know(tmp_path):
    """While searching MoveIt may still have an old window with its wall, whose face is as far in front of the glass as the sill
    (scene_objects.py). Here that wall has no opening at all, so it covers every size and place of a window 0.6 m away."""
    sill = generate.SCENE["frame_lip"] - generate.SCENE["frame_depth"] + generate.SCENE["sill_depth"]
    m, d = simlib.load_scene(make_scene(tmp_path, "board", distance=0.6 - sill, width=2.4, height=2.4, center_height=0.45).mjcf,
                             self_collisions=True)
    for q in (a + s * (b - a) for a, b in zip(POSES[:-1], POSES[1:], strict=True) for s in np.linspace(0, 1, 15)):
        assert not simlib.contacts(m, d, q), q.round(2)


def test_the_image_is_not_sideways():
    """The segmentation knows windows best upright or upside down."""
    m, d = simlib.load_scene()
    for q in POSES:
        simlib.contacts(m, d, q)                                # sets the pose
        right, up = d.cam("depth_camera").xmat.reshape(3, 3).T[:2]
        assert abs(np.sin(np.arctan2(right[2], up[2]))) < np.sin(np.radians(15)), q

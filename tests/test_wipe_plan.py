"""The shared run parameters are safe by default, and the state messages survive a round trip."""
from pathlib import Path

import numpy as np
import pytest
import simlib
import yaml
from window_washer import topics

POC = Path(__file__).resolve().parents[1] / "ros_ws" / "src" / "window_washer" / "config" / "poc.yaml"


@pytest.fixture(scope="module")
def poc():
    return yaml.safe_load(POC.read_text())["/**"]["ros__parameters"]


def test_default_run_does_not_touch_the_surface_and_is_slow(poc):
    assert poc["press_depth"] <= -0.02                     # dry run: well off the surface
    assert 0 < poc["wipe_speed"] < poc["max_tcp_speed"] and 0 < poc["transfer_speed"] < poc["max_tcp_speed"]
    assert poc["max_tcp_speed"] <= 0.05                    # first runs on the arm: <= 50 mm/s (CLAUDE.md)


def test_home_pose_is_free_and_off_the_glass(poc):
    q = np.array(poc["home_q"])
    m, d = simlib.load_scene(self_collisions=True)
    rng = np.random.default_rng(0)
    for dq in [np.zeros(7), *rng.uniform(-0.1, 0.1, (30, 7))]:
        assert not simlib.contacts(m, d, q + dq)
    simlib.contacts(m, d, q)
    assert m.body("window").pos[0] - d.site("tool_tcp").xpos[0] > 0.2
    assert np.abs(q).max() < np.pi - 1.0                   # MoveIt limits the joints to +-180 deg
    assert d.site("camera_link").xmat.reshape(3, 3)[0, 0] > 0.9       # the camera looks towards the window


def test_state_round_trip():
    assert topics.parse_state(topics.format_state(topics.LANE, 2)) == (topics.LANE, "2")
    assert topics.parse_state(topics.format_state(topics.STOPPED, "force: 41 N")) == (topics.STOPPED, "force: 41 N")
    assert topics.parse_state(topics.format_state(topics.DONE)) == (topics.DONE, "")

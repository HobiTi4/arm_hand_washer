"""The way straight back from the surface after a stop, the straight way between view poses, and safety.check_retreat."""
import numpy as np
import pytest
import simlib
import yaml
from conftest import ROOT
from window_washer.kinematics import ArmKinematics
from window_washer.safety import Limits, SafetyModel, blade_depth, check_retreat, check_transfer, lane_velocities
from window_washer.simple_paths import joint_line, straight_back
from window_washer.strokes import tcp_rotation
from window_washer.window import Window

POC = yaml.safe_load((ROOT / "ros_ws/src/window_washer/config/poc.yaml").read_text())["/**"]["ros__parameters"]
LIMITS = Limits(**{name: POC[name] for name in Limits.__dataclass_fields__})
WINDOW = Window.from_yaml(simlib.WINDOW_SIM)


@pytest.fixture(scope="module")
def arm():
    return ArmKinematics(str(simlib.TOOL_XML))


@pytest.fixture(scope="module")
def kin():
    return SafetyModel(simlib.TOOL_XML)


@pytest.fixture(scope="module")
def pressed(arm):
    """Joints far from their limits with the blade 5 mm behind the surface, upright, in the middle of the window."""
    seeds = np.random.default_rng(0).uniform(-2, 2, (200, 7))
    q, ok = arm.ik(seeds, WINDOW.position - 0.005 * WINDOW.normal, tcp_rotation(WINDOW, 10.0))
    margin = np.minimum(q - arm.lower, arm.upper - q).min(axis=1)
    return q[np.argmax(np.where(ok, margin, -1))]


def test_straight_back(arm, kin, pressed):
    t, q = straight_back(WINDOW, pressed, arm, 0.055)
    assert check_retreat(t, q, WINDOW, LIMITS, kin) == []
    p, R = arm.fk(q)
    way = p - p[0]
    assert np.allclose(way[-1], 0.055 * WINDOW.normal, atol=1e-5) and np.allclose(R, R[0], atol=1e-5)
    assert np.linalg.norm(way - np.outer(way @ WINDOW.normal, WINDOW.normal), axis=1).max() < 1e-5     # no scraping sideways
    assert np.linalg.norm(np.diff(p, axis=0), axis=1).max() / np.diff(t).min() < 0.0155
    assert np.allclose(q[0], pressed)                                                  # it begins where the arm stands
    tcp, blade, _ = kin.path(q[-1:])
    assert blade_depth(WINDOW, tcp, blade)[0] == pytest.approx(-0.05, abs=1e-4)


def test_straight_back_that_the_arm_cannot_do(arm, pressed):
    with pytest.raises(ValueError, match="out of reach"):
        straight_back(WINDOW, pressed, arm, 1.5)


def test_check_retreat_finds_every_wrong_way(arm, kin, pressed):
    t, q = straight_back(WINDOW, pressed, arm, 0.055)
    short_t, short = straight_back(WINDOW, pressed, arm, 0.010)
    deeper = np.vstack([q[0], arm.ik(q[:1], arm.fk(q[:1])[0] - 0.001 * WINDOW.normal, arm.fk(q[:1])[1][0])[0], q[1:]])
    for times, path, reason in ((t, q[::-1], "towards the surface"), (np.r_[t, t[-1] + 0.05], deeper, "towards the surface"),
                                (short_t, short, "it ends 5 mm in front"), (t / 5, q, "faster than 0.05 m/s")):
        assert any(reason in p for p in check_retreat(times, path, WINDOW, LIMITS, kin)), reason


def test_joint_line(kin):
    a, b = np.array(POC["home_q"]), np.array(POC["home_q"]) + [0.3, -0.4, 0.5, -0.2, 0.1, 0.3, 1.2]
    t, q = joint_line(a, b, kin, 0.04, 0.5)
    assert np.allclose(q[0], a) and np.allclose(q[-1], b)
    assert np.allclose((q - a) / (b - a), ((q - a) / (b - a))[:, :1])                   # all joints together: a straight line
    tcp, _, points = kin.path(q)
    speeds = np.linalg.norm(np.diff(np.concatenate([tcp[:, None], points], axis=1), axis=0), axis=2) / np.diff(t)[:, None]
    joints = np.diff(q, axis=0) / np.diff(t)[:, None]
    assert 0.038 < speeds.max() <= 0.0401 and np.abs(joints).max() <= 0.5               # every point of the arm, not only the TCP
    assert np.abs(joints[[0, -1]]).max() < 0.02                                         # from rest to rest
    slow_t, _ = joint_line(a, b, kin, 10.0, 0.1)                                        # now the joints are the limit
    assert slow_t[-1] == pytest.approx(1.2 / 0.1 + 0.5, abs=0.06)
    assert len(joint_line(a, a + 1e-4, kin, 0.04, 0.5)[0]) == 1                         # already there


def test_way_through_the_view_poses_stays_behind_the_nearest_surface(kin):
    """The search moves in straight lines between home_q and the view poses, checked against a surface 0.6 m ahead."""
    if "view_poses" not in POC:
        pytest.skip("perception is not merged yet")
    nearest = Window(np.array([0.6, 0.0, 0.45]), np.array([[0.0, 0, -1], [-1, 0, 0], [0, 1, 0]]), 1.2, 1.2, "link_base")
    tour = [POC["home_q"], *np.reshape(POC["view_poses"], (-1, 7)), POC["home_q"]]
    for a, b in zip(tour[:-1], tour[1:], strict=True):
        t, q = joint_line(a, b, kin, POC["transfer_speed"], LIMITS.max_joint_speed)
        assert check_transfer(t, q, lane_velocities(t, q), nearest, LIMITS, kin) == []

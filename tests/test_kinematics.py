"""Batched kinematics (window_washer.kinematics) agree with MuJoCo; IK reaches the pose or says it did not."""
import numpy as np
import pytest
import simlib
from window_washer.contact_force import ArmModel
from window_washer.kinematics import ArmKinematics


@pytest.fixture(scope="module")
def arm():
    return ArmKinematics(simlib.TOOL_XML)


def random_q(arm, n, seed=0):
    return np.random.default_rng(seed).uniform(arm.lower, arm.upper, (n, 7))


def test_fk_and_jacobian_are_those_of_mujoco(arm):
    model, q = ArmModel(simlib.TOOL_XML), random_q(arm, 20)
    p, R, J = arm.fk(q, jacobian=True)
    for i in range(len(q)):
        J_tcp = model.evaluate(q[i])[1]
        R_mj = model.d.site_xmat[model.site].reshape(3, 3)
        assert np.allclose(p[i], model.d.site_xpos[model.site], atol=1e-9)
        assert np.allclose(R[i], R_mj, atol=1e-9)
        assert np.allclose(J[i], np.vstack([R_mj @ J_tcp[:3], R_mj @ J_tcp[3:]]), atol=1e-9)


def test_limits_are_those_of_moveit(arm):
    """MoveIt allows +-180 deg where the arm and its MJCF model can turn +-360 deg."""
    assert np.allclose(arm.upper[::2], np.pi) and np.allclose(arm.lower[::2], -np.pi)
    assert np.all(arm.lower[1::2] > -np.pi) and np.all(arm.upper <= np.pi)


def test_ik_reaches_the_pose_near_the_start(arm):
    q = random_q(arm, 200)
    p, R = arm.fk(q)
    start = q + np.random.default_rng(1).uniform(-0.05, 0.05, q.shape)
    found, ok = arm.ik(start, p, R)
    assert ok.mean() > 0.95                                               # a few start next to a singular pose
    p2, R2 = arm.fk(found[ok])
    assert np.abs(p2 - p[ok]).max() < 2e-6 and np.abs(R2 - R[ok]).max() < 4e-6
    assert np.median(np.abs(found - start).max(axis=1)) < 0.1             # the nearest solution, not any


def test_ik_says_when_it_fails(arm):
    q = random_q(arm, 5)
    p, R = arm.fk(q)
    assert not arm.ik(q, np.array([3.0, 0, 0]), R)[1].any()               # out of reach
    # turned by 180 deg: the cross products of the axes are all zero there, but it is as wrong as it can be
    assert not arm.ik(q, p, R @ np.diag([-1.0, -1, 1]), iters=0)[1].any()
    assert arm.ik(q, p, R, iters=0)[1].all()

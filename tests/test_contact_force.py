"""Contact force from joint torques (window_washer.contact_force): the damped J^T inverse, removal of the torque offset."""
import numpy as np
import pytest
import simlib
from window_washer.contact_force import ArmModel, TorqueMismatch, external_wrench, normal_force, torque_offset

HOME_Q = np.array([-0.62, -0.63, -0.44, 1.36, 1.08, 1.35, -0.69])     # home_q of poc.yaml
BIAS = np.array([1.6, -1.6, 1.2, -1.0, 0.8, 0.5, -0.4])               # [N*m] 2 % of the motor limits


def test_wrench_is_recovered_from_joint_torques():
    rng = np.random.default_rng(1)
    J = rng.normal(size=(6, 7))                   # a well-conditioned 7-dof Jacobian
    w = np.array([1.5, -2.0, 20.0, 0.3, -0.1, 0.05])
    est = external_wrench(J, J.T @ w)
    assert np.allclose(est, w, atol=1e-3)   # default damping: a negligible bias
    assert normal_force(est) == est[2]
    assert np.allclose(external_wrench(J, np.zeros(7)), 0.0)


def test_damping_bounds_the_estimate_near_a_singularity():
    rng = np.random.default_rng(2)
    U, _, Vt = np.linalg.svd(rng.normal(size=(6, 7)))
    s = np.array([1.0, 0.8, 0.6, 0.5, 0.4, 1e-6])           # last direction almost lost
    J = U @ np.diag(s) @ Vt[:6]
    tau = J.T @ np.array([0, 0, 20.0, 0, 0, 0]) + 0.1 * Vt[5]    # a small torque error along the weak direction
    undamped = external_wrench(J, tau, damping=0.0)
    damped = external_wrench(J, tau, damping=0.05)
    assert np.linalg.norm(undamped) > 1e4               # the plain inverse blows the error up by 1 / s_min
    assert np.linalg.norm(damped) < 30.0                # damping keeps it bounded
    # the well-observed directions are still recovered
    w_true = np.array([0, 0, 20.0, 0, 0, 0])
    strong = U[:, :5]
    assert np.allclose(strong.T @ damped, strong.T @ w_true, atol=0.5)


@pytest.fixture(scope="module")
def model():
    return ArmModel(simlib.TOOL_XML)


def standing(model, q, tau_error, n=100, noise=0.3):
    """n samples (q, tau) of an arm standing at q; tau = model torques + tau_error + noise [N*m]."""
    rng = np.random.default_rng(3)
    return np.tile(q, (n, 1)), model.evaluate(q)[0] + tau_error + rng.normal(0.0, noise, (n, 7))


def test_offset_removes_a_torque_bias_in_other_poses(model):
    offset = torque_offset(model, *standing(model, HOME_Q, BIAS))
    q = simlib.WORK_Q
    tau_model, J = model.evaluate(q)
    tau = tau_model + BIAS + J.T @ np.array([0, 0, 20.0, 0, 0, 0])
    assert abs(normal_force(model.wrench(q, tau)) - 20.0) > 2.0            # what the bias does without zeroing
    assert abs(normal_force(model.wrench(q, tau - offset)) - 20.0) < 1.0


def test_offset_is_not_taken_from_a_moving_arm_or_too_few_samples(model):
    q, tau = standing(model, HOME_Q, BIAS)
    q[:, 3] += np.linspace(0.0, 0.01, len(q))
    for samples in ((q, tau), (q[:5], tau[:5]), ([], [])):
        with pytest.raises(ValueError) as e:
            torque_offset(model, *samples)
        assert not isinstance(e.value, TorqueMismatch)         # nothing wrong with the efforts: just try again


@pytest.mark.parametrize("wrong", [lambda t: 0 * t, lambda t: -t, lambda t: 0.1 * t, lambda t: 1000 * t],
                         ids=["zero", "wrong sign", "motor currents", "N*mm"])
def test_efforts_that_are_no_torques_are_refused(model, wrong):
    q, tau = standing(model, HOME_Q, 0 * BIAS)
    with pytest.raises(TorqueMismatch):
        torque_offset(model, q, wrong(tau))


def test_a_blade_pressed_hard_is_not_zeroed_away(model):
    J = model.evaluate(HOME_Q)[1]
    with pytest.raises(TorqueMismatch):
        torque_offset(model, *standing(model, HOME_Q, J.T @ np.array([0, 0, 20.0, 0, 0, 0])))

"""Contact force from joint torques (window_washer.contact_force): the damped J^T inverse, pure numpy."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros_ws" / "src" / "window_washer"))
from window_washer.contact_force import external_wrench, normal_force  # noqa: E402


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

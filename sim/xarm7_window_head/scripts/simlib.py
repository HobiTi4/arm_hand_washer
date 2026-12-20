"""Shared MuJoCo helpers for scene_window.xml: inverse kinematics of the TCP and a joint controller.

The scene's arm joints are the first 7 dofs (qpos[:7]); actuators are joint torque motors (tau1..tau7).
"""
import mujoco
import numpy as np

# Working pose: rubber edge on the glass at 1.30 m, blade horizontal (in the zero pose the blade hits the stand)
WORK_Q = np.array([3.142, 1.624, 0.0, 0.132, 0.0, 0.69, 1.571])


def ik(m, d, site, p_des, R_des, q0=WORK_Q, iters=300, tol=1e-6):
    """Damped least squares on the pose of `site` (name or id): returns (q, error norm).

    Uses d as scratch: d.qpos[:7] is left at the result. Joints are clipped to their limits.
    """
    sid = m.site(site).id if isinstance(site, str) else site
    q = np.array(q0, float)
    J = np.zeros((6, m.nv))
    err = np.inf
    for _ in range(iters):
        d.qpos[:7] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        R = d.site_xmat[sid].reshape(3, 3)
        e = np.r_[p_des - d.site_xpos[sid], 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))]
        err = np.linalg.norm(e)
        if err < tol:
            break
        mujoco.mj_jacSite(m, d, J[:3], J[3:], sid)
        Jq = J[:, :7]
        q = np.clip(q + Jq.T @ np.linalg.solve(Jq @ Jq.T + 1e-4 * np.eye(6), e), m.jnt_range[:7, 0], m.jnt_range[:7, 1])
    d.qpos[:7] = q
    mujoco.mj_kinematics(m, d)
    return q, err


def pd_gravity(m, d, q_des, qd_des=None, kp=(800, 800, 600, 500, 300, 200, 100), kd=(60, 60, 45, 40, 20, 15, 8)):
    """Joint torques for d.ctrl: PD to (q_des, qd_des) plus gravity/Coriolis compensation, clipped to the motor limits."""
    qd_des = np.zeros(7) if qd_des is None else qd_des
    tau = np.asarray(kp) * (q_des - d.qpos[:7]) + np.asarray(kd) * (qd_des - d.qvel[:7]) + d.qfrc_bias[:7]
    return np.clip(tau, m.actuator_ctrlrange[:7, 0], m.actuator_ctrlrange[:7, 1])

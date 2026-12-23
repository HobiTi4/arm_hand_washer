"""Contact force at the TCP estimated from joint torques (no F/T sensor on the arm). Monitor only.

tau_ext = tau_measured - tau_model(q, qd)          external joint torques; tau_model: gravity, Coriolis, joint damping
tau_ext = J^T w   ->   w = (J J^T + l^2 I)^-1 J tau_ext   damped least squares

The returned wrench [fx fy fz mx my mz] is what the tool applies to the environment, at the TCP, in the TCP frame:
fz is the normal force pressing the blade into the glass (TCP z points into the glass).
Torque units N*m, forces N. ArmModel computes J and tau_model with the MuJoCo model of the arm + tool.
"""
import numpy as np

JOINTS = [f"joint{i}" for i in range(1, 8)]


def external_wrench(J, tau_ext, damping=1e-3):
    """Wrench w (6,) with J^T w = tau_ext, damped; J (6, n) maps joint velocities to [v, omega] of the TCP."""
    J = np.asarray(J, float)
    return np.linalg.solve(J @ J.T + damping**2 * np.eye(6), J @ np.asarray(tau_ext, float))


def normal_force(wrench):
    """Force pressing the blade into the glass [N]: the TCP z component of the tool -> environment wrench."""
    return float(wrench[2])


class ArmModel:
    """Jacobian of the TCP and gravity/Coriolis/joint damping torques of the arm + tool from a MuJoCo model (e.g. xarm7_tool.xml).

    Joints are joint1..joint7; any other dof (the blade compliance slide) is held at 0. `model` is a path or an MjModel.
    """

    def __init__(self, model, site="tool_tcp"):
        import mujoco  # only the model needs MuJoCo; the functions above are plain numpy
        self._mj = mujoco
        self.m = model if isinstance(model, mujoco.MjModel) else mujoco.MjModel.from_xml_path(str(model))
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site(site).id
        self.qadr = [self.m.jnt_qposadr[self.m.joint(j).id] for j in JOINTS]
        self.dadr = [self.m.jnt_dofadr[self.m.joint(j).id] for j in JOINTS]

    def evaluate(self, q, qd=None):
        """(tau_model (7,), J (6, 7) in the TCP frame) at joint positions q and velocities qd (default 0)."""
        self.d.qpos[:] = 0.0
        self.d.qvel[:] = 0.0
        self.d.qpos[self.qadr] = q
        if qd is not None:
            self.d.qvel[self.dadr] = qd
        self._mj.mj_forward(self.m, self.d)
        J = np.zeros((6, self.m.nv))
        self._mj.mj_jacSite(self.m, self.d, J[:3], J[3:], self.site)
        R = self.d.site_xmat[self.site].reshape(3, 3)
        J_tcp = np.vstack([R.T @ J[:3, self.dadr], R.T @ J[3:, self.dadr]])
        # the motors also overcome the joint damping (qfrc_passive = -damping * qd), several N at the TCP while wiping
        return (self.d.qfrc_bias - self.d.qfrc_passive)[self.dadr], J_tcp

    def wrench(self, q, tau_measured, qd=None, damping=1e-3):
        """Tool -> environment wrench at the TCP, in the TCP frame, from measured joint torques."""
        tau_model, J = self.evaluate(q, qd)
        # the motors hold the arm against the contact: tau_measured = tau_model - J^T w_env->tool = tau_model + J^T w
        return external_wrench(J, np.asarray(tau_measured, float) - tau_model, damping)

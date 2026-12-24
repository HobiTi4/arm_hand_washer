"""Forward and inverse kinematics of the arm + tool for many configurations at once (numpy, no ROS).

The chain is read from the generated MuJoCo model (xarm7_tool.xml), so the TCP is the same as in the simulation, in
contact_force.ArmModel and in MoveIt (link_tcp). All poses are in link_base. The planner solves thousands of IK
problems per run; one batched numpy step for 1000 arms costs about as much as 20 single MuJoCo steps.
"""
import numpy as np

from window_washer.contact_force import JOINTS


def _cross(a, b):
    """Cross products along the last axis (np.cross is several times slower on small arrays)."""
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def rotation_error(R, R_des):
    """(n, 3) rotation vectors (sin of the angle times the axis) that turn R (n, 3, 3) towards R_des."""
    return 0.5 * _cross(R.transpose(0, 2, 1), R_des.transpose(0, 2, 1)).sum(axis=1)


class ArmKinematics:
    """TCP pose, Jacobian and IK of joint1..joint7; the blade compliance is at rest. `model` is a path or an MjModel.

    lower, upper: (7,) joint limits [rad]: those of the model, but at most +-180 deg as MoveIt has them ("limited").
    """

    def __init__(self, model, site="tool_tcp"):
        import mujoco  # only to read the model, as in contact_force
        m = model if isinstance(model, mujoco.MjModel) else mujoco.MjModel.from_xml_path(str(model))
        joints = [m.joint(j).id for j in JOINTS]
        if np.any(m.jnt_pos[joints]) or not np.allclose(m.jnt_axis[joints], [0, 0, 1]):
            raise ValueError("every arm joint must turn about the z axis of its link")
        self.lower = np.maximum(m.jnt_range[joints, 0], -np.pi)
        self.upper = np.minimum(m.jnt_range[joints, 1], np.pi)

        def to_base(name_or_id, pos, quat):          # pose of a body-fixed frame in link_base with every joint at 0
            R, body = np.zeros(9), name_or_id
            mujoco.mju_quat2Mat(R, quat)
            R, p = R.reshape(3, 3), np.array(pos)
            while m.body(body).name != "link_base":
                Rb = np.zeros(9)
                mujoco.mju_quat2Mat(Rb, m.body_quat[body])
                Rb = Rb.reshape(3, 3)
                p, R, body = Rb @ p + m.body_pos[body], Rb @ R, m.body_parentid[body]
            return p, R

        frames = [to_base(m.jnt_bodyid[j], np.zeros(3), np.array([1.0, 0, 0, 0])) for j in joints]
        s = m.site(site).id
        frames.append(to_base(m.site_bodyid[s], m.site_pos[s], m.site_quat[s]))
        # fixed offset of every frame in the previous one: joint1 in link_base, ..., TCP in link7
        self._offsets, p0, R0 = [], np.zeros(3), np.eye(3)
        for p, R in frames:
            self._offsets.append((R0.T @ (p - p0), R0.T @ R))
            p0, R0 = p, R

    def fk(self, q, jacobian=False):
        """TCP positions (n, 3) and rotations (n, 3, 3) at q (n, 7); with jacobian=True also J (n, 6, 7), which maps
        joint velocities to [v, omega] of the TCP in link_base axes."""
        q = np.asarray(q, float)
        n = len(q)
        p, R = np.zeros((n, 3)), np.broadcast_to(np.eye(3), (n, 3, 3))
        origins, axes = np.empty((n, 7, 3)), np.empty((n, 7, 3))
        for i, (dp, dR) in enumerate(self._offsets):
            p, R = p + R @ dp, (R.reshape(-1, 3) @ dR).reshape(n, 3, 3)
            if i < 7:
                origins[:, i], axes[:, i] = p, R[:, :, 2]
                c, s = np.cos(q[:, i, None]), np.sin(q[:, i, None])
                R = np.stack([c * R[:, :, 0] + s * R[:, :, 1], c * R[:, :, 1] - s * R[:, :, 0], R[:, :, 2]], axis=2)
        if not jacobian:
            return p, R
        J = np.concatenate([_cross(axes, p[:, None] - origins), axes], axis=2).transpose(0, 2, 1)
        return p, R, J

    def ik(self, q0, p_des, R_des, iters=60, tol=1e-6, damping=1e-2, max_step=0.3):
        """Joint positions (n, 7) next to q0 (n, 7) that bring the TCP to p_des (n, 3) or (3,), R_des (3, 3), and
        (n,) bool: converged. Damped least squares, so the joints move as little as possible; joint limits are not
        looked at."""
        q = np.array(q0, float)
        p_des = np.broadcast_to(p_des, (len(q), 3))
        R_des = np.broadcast_to(R_des, (len(q), 3, 3))
        ok = np.zeros(len(q), bool)
        for k in range(iters + 1):
            todo = np.flatnonzero(~ok)
            p, R, J = self.fk(q[todo], jacobian=True)
            e = np.concatenate([p_des[todo] - p, rotation_error(R, R_des[todo])], axis=1)
            # a rotation that is off by 180 deg has no error by the cross product, but a negative trace
            ok[todo] = (np.linalg.norm(e, axis=1) < tol) & (np.einsum("nij,nij->n", R, R_des[todo]) > 0)
            if k == iters or ok.all():
                return q, ok
            Jt = J.transpose(0, 2, 1)
            dq = (Jt @ np.linalg.solve(J @ Jt + damping**2 * np.eye(6), e[:, :, None]))[:, :, 0]
            dq *= np.minimum(1.0, max_step / np.maximum(np.abs(dq).max(axis=1, keepdims=True), 1e-9))
            q[todo[~ok[todo]]] += dq[~ok[todo]]

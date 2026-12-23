"""The xArm7 of a scene MJCF as a stiff position servo that follows timed joint trajectories, as the real arm does.

No ROS here: the node is mujoco_arm.py. Trajectories are interpolated, checked and stopped as ros2_control's
joint_trajectory_controller (JTC) does with the settings of xarm_controller/config/xarm7_controllers.yaml.
"""
import math
from dataclasses import dataclass

import mujoco
import numpy as np

from window_washer.contact_force import JOINTS

# Joint servo: stiffness [N*m/rad] and damping [N*m*s/rad]. The TCP gives way by ~0.1 mm at 20 N on the glass; much
# higher gains chatter when the 1 ms physics step hits the torque limits.
KP = np.array([8e4, 8e4, 5e4, 5e4, 2e4, 2e4, 5e3])
KD = np.array([800.0, 800, 500, 500, 200, 200, 50])
# Contact softness of blade and surface (MuJoCo solref: time constant [s], damping ratio). The blade's 4000 N/m spring
# already stands for the rubber and the stem; the softer contact of the MJCF would be a second spring in series with it
# (1 mm of the 5 mm press at 20 N). Stiffer than this chatters; as it is, a light press (< 10 N) loses contact for single
# steps while sliding, so read the force as a mean over some steps (run).
CONTACT_SOLREF = (0.01, 1.0)
# Tolerances of xarm7_controllers.yaml [rad]; it sets none for joint7
PATH_TOLERANCE = np.array([1.0] * 6 + [np.inf])
GOAL_TOLERANCE = np.array([0.01] * 6 + [np.inf])
GOAL_TIME = 0.5                      # [s] after the last point to get within the goal tolerance

SUCCEEDED = "succeeded"
PATH_VIOLATED = "path tolerance violated"
GOAL_VIOLATED = "goal tolerance violated"


class JointPath:
    """Timed joint positions, optionally with velocities and accelerations. Between the points: linear (positions only),
    cubic (+ velocities) or quintic (+ accelerations); before the first and after the last point it stands still."""

    def __init__(self, t, q, qd=None, qdd=None):
        self.t, self.q = np.asarray(t, float), np.asarray(q, float)
        T = np.diff(self.t)[:, None]
        q0, dq = self.q[:-1], np.diff(self.q, axis=0)
        self.c = np.zeros((6, *dq.shape))                       # polynomial coefficients of every segment
        self.c[0] = q0
        if qd is None:
            self.c[1] = dq / T
            return
        qd = np.asarray(qd, float)
        v0, v1 = qd[:-1], qd[1:]
        self.c[1] = v0
        if qdd is None:
            self.c[2] = (3 * dq / T - 2 * v0 - v1) / T
            self.c[3] = (v0 + v1 - 2 * dq / T) / T**2
            return
        qdd = np.asarray(qdd, float)
        a0, a1 = qdd[:-1], qdd[1:]
        self.c[2] = a0 / 2
        self.c[3] = (20 * dq - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T**2) / (2 * T**3)
        self.c[4] = (-30 * dq + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T**2) / (2 * T**4)
        self.c[5] = (12 * dq - 6 * (v1 + v0) * T + (a1 - a0) * T**2) / (2 * T**5)

    def sample(self, t):
        """(q, qd) at time t [s]."""
        if t <= self.t[0] or t >= self.t[-1]:
            return self.q[0 if t <= self.t[0] else -1], np.zeros(self.q.shape[1])
        i = self.t.searchsorted(t, side="right") - 1
        s, c = t - self.t[i], self.c[:, i]
        s2, s3, s4 = s * s, s**3, s**4
        return np.array([1.0, s, s2, s3, s4, s4 * s]) @ c, np.array([0.0, 1.0, 2 * s, 3 * s2, 4 * s3, 5 * s4]) @ c


@dataclass
class Motion:
    """A trajectory being followed. result: "" while it runs, then SUCCEEDED or why it stopped."""
    path: JointPath
    path_tolerance: np.ndarray
    goal_tolerance: np.ndarray
    goal_time: float
    t: float = 0.0
    result: str = ""


def seven(ids):
    """The seven consecutive ids of the arm's joints as a slice (much faster than an index array in every step)."""
    assert list(ids) == list(range(ids[0], ids[0] + 7)), ids
    return slice(int(ids[0]), int(ids[0]) + 7)


class ArmSim:
    """Physics of a scene MJCF with the arm held by the servo, starting at rest in pose q0 (nothing may touch there).
    Call step() once per physics step (m.opt.timestep)."""

    def __init__(self, scene_xml, q0):
        self.m = m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(m)
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET          # no silent jump to the zero pose
        self.qadr = seven([m.joint(j).qposadr[0] for j in JOINTS])
        self.dadr = seven([m.joint(j).dofadr[0] for j in JOINTS])
        self.act = seven([m.actuator(f"tau{i}").id for i in range(1, 8)])
        self.surface, self.rubber = m.geom("glass").id, m.geom("tool_rubber").id
        m.geom_solref[[self.surface, self.rubber]] = CONTACT_SOLREF
        # the scene's torque motors become position servos inside MuJoCo (its implicit integrator needs the damping term
        # to stay stable); the torque limits stay
        m.actuator_biastype[self.act] = mujoco.mjtBias.mjBIAS_AFFINE
        m.actuator_gainprm[self.act, 0] = KP
        m.actuator_biasprm[self.act, 1], m.actuator_biasprm[self.act, 2] = -KP, -KD
        m.actuator_forcelimited[self.act], m.actuator_ctrllimited[self.act] = 1, 0
        m.actuator_forcerange[self.act] = m.actuator_ctrlrange[self.act]
        self.d.qpos[self.qadr] = q0
        mujoco.mj_forward(m, self.d)
        if self.d.ncon:
            raise ValueError(f"the arm starts in contact: {self.unexpected_contacts() or 'blade on the surface'}")
        self.motion = None
        self.q_des, self.qd_des = self.q, np.zeros(7)
        self._command()
        mujoco.mj_forward(m, self.d)                            # the efforts are right before the first step, too

    @property
    def q(self):
        return self.d.qpos[self.qadr].copy()

    @property
    def qd(self):
        return self.d.qvel[self.dadr].copy()

    @property
    def effort(self):
        """Motor torques [N*m]: gravity, contact and the friction of the moving joints."""
        return self.d.qfrc_actuator[self.dadr].copy()

    def surface_force(self):
        """Normal force on the surface [N]."""
        f, total = np.zeros(6), 0.0
        for i in np.flatnonzero((self.d.contact.geom == self.surface).any(axis=1)):
            mujoco.mj_contactForce(self.m, self.d, i, f)
            total += f[0]
        return total

    def unexpected_contacts(self):
        """Touching pairs of geom (or body) names, except the blade on the surface."""
        name = lambda g: self.m.geom(g).name or self.m.body(self.m.geom_bodyid[g]).name
        return sorted({(name(a), name(b)) for a, b in self.d.contact.geom.tolist() if {a, b} != {self.surface, self.rubber}})

    def start(self, t, q, qd=None, qdd=None, elapsed=0.0, path_tolerance=PATH_TOLERANCE, goal_tolerance=GOAL_TOLERANCE,
              goal_time=GOAL_TIME):
        """Follow a trajectory from now on, replacing a running one; returns its Motion. t counts from the start of the
        trajectory, which was `elapsed` seconds ago (negative: still ahead). The first point, if it is still ahead, is
        reached from the present setpoint."""
        if t[0] > elapsed:
            before = lambda x, x0: None if x is None else np.vstack([x0, x])
            t, q, qd, qdd = np.r_[elapsed, t], before(q, self.q_des), before(qd, self.qd_des), before(qdd, np.zeros(7))
        if self.motion:
            self.motion.result = "replaced by a new trajectory"
        self.motion = Motion(JointPath(t, q, qd, qdd), path_tolerance, goal_tolerance, goal_time, elapsed)
        return self.motion

    def stop(self, reason):
        """End the running motion and hold the present position."""
        if self.motion:
            self.motion.result, self.motion = reason, None
        self.q_des, self.qd_des = self.q, np.zeros(7)

    def _command(self):
        """Setpoint of the servo, with the velocity and the gravity / Coriolis torques fed forward."""
        self.d.ctrl[self.act] = self.q_des + (KD * self.qd_des + self.d.qfrc_bias[self.dadr]) / KP

    def run(self, n):
        """n physics steps; returns the mean normal force on the surface during them [N]."""
        total = 0.0
        for _ in range(n):
            self.step()
            total += self.surface_force()
        return total / n if n else self.surface_force()

    def step(self):
        """One physics step, and the end of the motion if it arrived or left its tolerances."""
        mo = self.motion
        if mo:
            mo.t += self.m.opt.timestep
            self.q_des, self.qd_des = mo.path.sample(mo.t)
        self._command()
        mujoco.mj_step(self.m, self.d)
        if not math.isfinite(self.d.qpos.sum()):
            raise RuntimeError("the simulation became unstable")
        if not mo:
            return
        error = np.abs(self.d.qpos[self.qadr] - self.q_des)
        if mo.t < mo.path.t[-1]:
            if (error > mo.path_tolerance).any():
                self.stop(PATH_VIOLATED)
        elif (error <= mo.goal_tolerance).all():
            mo.result, self.motion = SUCCEEDED, None
        elif mo.t > mo.path.t[-1] + mo.goal_time:
            self.stop(GOAL_VIOLATED)

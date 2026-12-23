"""Shared MuJoCo helpers for scene_window.xml: loading (optionally with MoveIt-like self-collisions), contacts,
inverse kinematics of the TCP and a joint controller.

The scene's arm joints are the first 7 dofs (qpos[:7]); actuators are joint torque motors (tau1..tau7).
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

SIM = Path(__file__).resolve().parents[1]
SCENE_XML = SIM / "mjcf" / "scene_window.xml"                 # arm on a stand in front of a window
TOOL_XML = SIM / "mjcf" / "xarm7_tool.xml"                    # arm + tool only
CONFIG = SIM.parents[1] / "ros_ws" / "src" / "window_washer_description" / "config"
WINDOW_SIM = CONFIG / "window_sim.yaml"                       # the scene's window (ground truth)
ARM_LINKS = ("link_base", *(f"link{i}" for i in range(1, 8)))

# TCP orientation with the blade horizontal (along world y) and TCP z pressing into the glass (world +x)
R_PRESS = np.column_stack([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])

# Working pose: rubber edge on the glass at 1.30 m, blade horizontal, TCP z into the glass; free of collisions in both
# the physics model and the MoveIt-like one (load_scene(self_collisions=True)). In the zero pose the blade hits the stand.
WORK_Q = np.array([1.846, 2.024, -0.974, 0.694, -1.611, 0.91, 2.59])
# The working pose of the old scene (glass 0.55 m away): the wrist folded over the arm base. MoveIt rejects it
# (link5/link6 on link_base and the stand); MuJoCo sees that only with load_scene(self_collisions=True).
FOLDED_Q = np.array([3.142, 1.624, 0.0, 0.132, 0.0, 0.69, 1.571])


def load_scene(path=SCENE_XML, self_collisions=False):
    """(MjModel, MjData after mj_forward) of a scene MJCF.

    self_collisions=True is for reachability / collision checks: the arm links then collide with each other, the tool
    (with the camera) and the world through their real meshes (convex hulls), as MoveIt checks them, instead of the
    slim proxies (which also leave self-collisions out). Physics runs keep the default model.
    """
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((Path(path).parent / compiler.get("meshdir", ".")).resolve()))
    if self_collisions:
        for body in root.iter("body"):
            for g in body.findall("geom"):
                arm = body.get("name") in ARM_LINKS
                # MuJoCo builds mesh hulls only for geoms that collide when compiled, so set this in the XML
                tool = not arm and (g.get("class") in ("tool_col", "rubber") or g.get("name") == "camera_body")
                if tool or (arm and g.get("type") == "mesh"):
                    g.set("contype", "3"), g.set("conaffinity", "2")      # robot <-> robot and robot <-> world
                elif arm:
                    g.set("contype", "0"), g.set("conaffinity", "0")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def contacts(m, d, q):
    """Contact pairs at arm pose q (blade compliance at rest), as sorted (geom or body name, geom or body name)."""
    d.qpos[:] = 0
    d.qpos[:7] = q
    mujoco.mj_forward(m, d)
    name = lambda g: m.geom(g).name or m.body(m.geom_bodyid[g]).name
    return {tuple(sorted((name(c.geom1), name(c.geom2)))) for c in d.contact[:d.ncon]}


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

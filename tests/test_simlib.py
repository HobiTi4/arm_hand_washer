"""Shared MuJoCo helpers: IK reaches the working pose, the joint controller holds the arm still."""
import sys
from pathlib import Path

import mujoco
import numpy as np

SIM = Path(__file__).resolve().parents[1] / "sim" / "xarm7_window_head"
sys.path.insert(0, str(SIM / "scripts"))
import simlib  # noqa: E402


def test_ik_puts_the_blade_on_the_glass():
    m = mujoco.MjModel.from_xml_path(str(SIM / "mjcf" / "scene_window.xml"))
    d = mujoco.MjData(m)
    gx = m.body("window").pos[0]
    R_des = np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]])   # blade along world y, tcp z into the glass
    q, err = simlib.ik(m, d, "tool_tcp", np.array([gx, 0.0, 1.30]), R_des)
    assert err < 1e-5
    assert np.allclose(d.site("tool_tcp").xpos, [gx, 0.0, 1.30], atol=1e-5)


def test_self_collisions_are_checked_through_the_link_meshes():
    folded = [3.142, 1.624, 0.0, 0.132, 0.0, 0.69, 1.571]        # wrist folded over the base (MoveIt rejects it too)
    m, d = simlib.load_scene()
    assert not any(a.startswith("link") and b.startswith("link") for a, b in simlib.contacts(m, d, folded))
    m, d = simlib.load_scene(self_collisions=True)
    assert ("link5", "link_base") in simlib.contacts(m, d, folded)
    assert simlib.contacts(m, d, simlib.WORK_Q) == {("glass", "tool_rubber")}


def test_pd_gravity_holds_the_working_pose():
    m = mujoco.MjModel.from_xml_path(str(SIM / "mjcf" / "scene_window.xml"))
    d = mujoco.MjData(m)
    q0 = simlib.WORK_Q - np.array([0, 0, 0, 0.15, 0, 0, 0])     # blade ~25 mm off the glass, nothing touches
    d.qpos[:7] = q0
    mujoco.mj_forward(m, d)
    assert d.ncon == 0
    for _ in range(2000):                                       # 2 s
        d.ctrl[:7] = simlib.pd_gravity(m, d, q0)
        mujoco.mj_step(m, d)
    assert np.abs(d.qpos[:7] - q0).max() < 2e-3
    assert np.abs(d.qvel[:7]).max() < 1e-2

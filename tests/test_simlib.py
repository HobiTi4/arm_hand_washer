"""Shared MuJoCo helpers: IK reaches the working pose, the joint controller holds the arm still."""
import mujoco
import numpy as np
import simlib


def test_ik_puts_the_blade_on_the_glass():
    m, d = simlib.load_scene()
    gx = m.body("window").pos[0]
    q, err = simlib.ik(m, d, "tool_tcp", np.array([gx, 0.0, 1.30]), simlib.R_PRESS)
    assert err < 1e-5
    assert np.allclose(d.site("tool_tcp").xpos, [gx, 0.0, 1.30], atol=1e-5)


def test_self_collisions_are_checked_through_the_link_meshes():
    m, d = simlib.load_scene()
    assert not any(a.startswith("link") and b.startswith("link") for a, b in simlib.contacts(m, d, simlib.FOLDED_Q))
    m, d = simlib.load_scene(self_collisions=True)
    assert ("link5", "link_base") in simlib.contacts(m, d, simlib.FOLDED_Q)
    assert simlib.contacts(m, d, simlib.WORK_Q) == {("glass", "tool_rubber")}
    # the camera is part of the tool: here it is 46 mm inside link5, and MoveIt rejects the pose
    camera_in_link5 = [-2.749, -1.179, -1.888, 2.435, 0.763, 2.841, -1.945]
    assert ("camera_body", "link5") in simlib.contacts(m, d, camera_in_link5)


def test_pd_gravity_holds_the_working_pose():
    m, d = simlib.load_scene()
    q0 = simlib.WORK_Q - np.array([0, 0, 0, 0.15, 0, 0, 0])     # blade ~25 mm off the glass, nothing touches
    d.qpos[:7] = q0
    mujoco.mj_forward(m, d)
    assert d.ncon == 0
    for _ in range(2000):                                       # 2 s
        d.ctrl[:7] = simlib.pd_gravity(m, d, q0)
        mujoco.mj_step(m, d)
    assert np.abs(d.qpos[:7] - q0).max() < 2e-3
    assert np.abs(d.qvel[:7]).max() < 1e-2

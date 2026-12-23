"""Helpers shared by the system tests: start / stop ROS processes, press the blade on the glass in MuJoCo."""
import os
import signal
import subprocess

import mujoco
import numpy as np
import simlib


def start(args, **popen_kwargs):
    """Popen in its own process group, so `ros2 run` / `ros2 launch` and the nodes they start are stopped together."""
    return subprocess.Popen(args, start_new_session=True, **popen_kwargs)


def stop(proc, timeout=20.0):
    """SIGINT the process group, then SIGKILL whatever of it is left."""
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def glass_normal_force(m, d):
    """Sum of the normal forces of all contacts with the glass [N]."""
    g, f, total = m.geom("glass").id, np.zeros(6), 0.0
    for i in range(d.ncon):
        if g in (d.contact[i].geom1, d.contact[i].geom2):
            mujoco.mj_contactForce(m, d, i, f)
            total += f[0]
    return total


def press(depth, height=1.30, settle_s=4.0):
    """Approach from 10 mm off the glass, press the TCP to `depth` [m] behind it (< 0: stop in front), settle under
    simlib.pd_gravity. Returns (m, d, q, motor torques, true normal force on the glass)."""
    m, d = simlib.load_scene()
    gx = m.body("window").pos[0]
    q_off, e1 = simlib.ik(m, d, "tool_tcp", np.array([gx - 0.010, 0.0, height]), simlib.R_PRESS)
    q_in, e2 = simlib.ik(m, d, "tool_tcp", np.array([gx + depth, 0.0, height]), simlib.R_PRESS, q0=q_off)
    assert max(e1, e2) < 1e-5
    d.qpos[:] = 0.0
    d.qpos[:7] = q_off
    mujoco.mj_forward(m, d)
    n_ramp, n = 500, int(settle_s / m.opt.timestep)
    for k in range(n):
        d.ctrl[:7] = simlib.pd_gravity(m, d, q_off + min(k / n_ramp, 1.0) * (q_in - q_off))
        mujoco.mj_step(m, d)
    # soft contacts let the pressed blade creep (~1e-3 rad/s): quasi-static, the joint damping torque is ~0.01 N*m
    assert np.abs(d.qvel[:7]).max() < 3e-3, "the arm did not settle"
    touching = {m.geom(c.geom1).name for c in d.contact} | {m.geom(c.geom2).name for c in d.contact}
    assert touching <= {"glass", "tool_rubber"}, f"unexpected contacts: {touching}"
    return m, d, d.qpos[:7].copy(), d.qfrc_actuator[:7].copy(), glass_normal_force(m, d)

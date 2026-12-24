"""Helpers shared by the system tests: start / stop ROS processes, press the blade on the glass in MuJoCo."""
import os
import signal
import subprocess

import mujoco
import numpy as np
import simlib
from window_washer.strokes import DRAG_DEG, tcp_rotation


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


def lane_path(m, d, window, u, v_top, v_bottom, depth, q0, speed=0.05, approach_dist=0.02, dt=0.02, ramp=0.4):
    """One lane as a timed joint path, [(t, q)...]: approach at 0.02 m/s, wipe down at `speed`, retract; every motion
    speeds up and slows down in `ramp` seconds. IK is warm-started from q0; it checks nothing but convergence (the real
    planner does the rest)."""
    b = d.body("link_base")
    R_base, p_base = b.xmat.reshape(3, 3).copy(), b.xpos.copy()
    R = R_base @ tcp_rotation(window, DRAG_DEG)
    off = -depth + approach_dist
    way = [(u, v_top, off), (u, v_top, -depth), (u, v_bottom, -depth), (u, v_bottom, off)]
    path, t, q = [], 0.0, np.asarray(q0, float)
    for a, b, v in zip(way[:-1], way[1:], (0.02, speed, 0.02), strict=True):
        length = np.linalg.norm(np.subtract(b, a))
        tt = np.linspace(0, length / v + ramp, round((length / v + ramp) / dt) + 1)
        way_done = np.cumsum(np.clip(np.minimum(tt, tt[-1] - tt) / ramp, 0, 1))
        for s in (way_done / way_done[-1])[1 if path else 0:]:
            uu, vv, dist = np.asarray(a) + s * np.subtract(b, a)
            q, err = simlib.ik(m, d, "tool_tcp", R_base @ (window.to_frame(uu, vv) + dist * window.normal) + p_base, R, q0=q)
            assert err < 1e-5, f"no IK at u={uu:.3f}, v={vv:.3f}"
            path.append((t, q))
            t += dt
    return path


def run_path(m, d, path, sample, rate=100):
    """Follow the timed joint path in MuJoCo with a stiff arm: pd_gravity plus the contact torques fed forward, so the
    blade force does not push the arm back (the real arm is a stiff position servo). Calls sample(t, d) at `rate` Hz."""
    t, q = np.array([p[0] for p in path]), np.array([p[1] for p in path])
    qd = np.gradient(q, t, axis=0)
    at = lambda x, s: np.array([np.interp(s, t, c) for c in x.T])
    every = round(1 / rate / m.opt.timestep)
    d.qpos[:], d.qvel[:] = 0.0, 0.0
    d.qpos[:7] = q[0]
    mujoco.mj_forward(m, d)
    for k in range(int((t[-1] - t[0]) / m.opt.timestep)):
        s = t[0] + k * m.opt.timestep
        d.ctrl[:7] = simlib.pd_gravity(m, d, at(q, s), at(qd, s)) - d.qfrc_constraint[:7]
        mujoco.mj_step(m, d)
        if k % every == 0:
            sample(s, d)

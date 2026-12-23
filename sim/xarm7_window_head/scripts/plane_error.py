#!/usr/bin/env python3
"""How precise must the glass plane be? Wipe one lane at 50 mm/s while the real glass is closer or farther than planned,
and plot the normal force. The arm is the stiff servo of window_washer.arm_sim, the plan is the nominal 5 mm press.

    python3 plane_error.py [out.png]        # 13 full lanes, twice: about 3 minutes
"""
import sys

import mujoco
import numpy as np
import simlib

ROS_PKG = simlib.SIM.parents[1] / "ros_ws" / "src" / "window_washer"
sys.path.insert(0, str(ROS_PKG))
from window_washer.arm_sim import ArmSim  # noqa: E402
from window_washer.strokes import DRAG_DEG, tcp_rotation  # noqa: E402
from window_washer.window import Window  # noqa: E402

PRESS, SPEED = 0.005, 0.05             # planned press depth [m] and wiping speed [m/s]
BAND = (15.0, 25.0)                    # [N] wanted normal force
MAX_FORCE = 35.0                       # [N] max_contact_force in config/poc.yaml
LANE_U = -0.085                        # an inner lane of the scene's window (strokes.lane_offsets)
# Arm pose at the top of this lane from which it is one continuous collision-free path to the bottom
LANE_TOP_Q = np.array([-0.544, -0.321, 0.405, 1.787, -2.146, -0.106, 0.758])


def smooth(t, T):
    """0 -> 1 over T seconds, standing still at both ends (minimum jerk)."""
    s = np.clip(t / T, 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s**2)


def lane(v_top=0.48, v_bottom=-0.48, dt=0.05):
    """(t, q, qd, wiping) of a lane: from 10 mm off the glass to the press depth in 2 s, 0.5 s of rest, down the lane
    at SPEED (0.5 s to reach it and to stop), 0.5 s of rest. wiping: the samples at full speed."""
    m, d = simlib.load_scene()
    win, base = Window.from_yaml(simlib.WINDOW_SIM), d.body("link_base")
    length, ramp = v_top - v_bottom, 0.5
    T = length / SPEED + ramp                                   # the ramps cover ramp / 2 seconds' worth of way each
    t = np.arange(0.0, 2.5 + T + 0.5 + dt / 2, dt)
    ts = np.clip(t - 2.5, 0.0, T)
    speed = lambda x: SPEED * np.minimum(smooth(x, ramp), smooth(T - x, ramp))
    fine = np.linspace(0.0, T, 5001)
    way = np.r_[0.0, np.cumsum((speed(fine[1:]) + speed(fine[:-1])) / 2 * np.diff(fine))]
    v = v_top - np.interp(ts, fine, way * length / way[-1])
    depth = PRESS - (0.010 + PRESS) * (1 - smooth(t, 2.0))
    R = base.xmat.reshape(3, 3) @ tcp_rotation(win, DRAG_DEG)
    q, path = LANE_TOP_Q, []
    for vi, zi in zip(v, depth, strict=True):
        p = base.xmat.reshape(3, 3) @ (win.to_frame(LANE_U, vi) - zi * win.normal) + base.xpos
        q, err = simlib.ik(m, d, "tool_tcp", p, R, q0=q)
        assert err < 1e-5, f"IK failed at v = {vi:.2f}"
        path.append(q)
    q = np.array(path)
    qd = np.gradient(q, dt, axis=0)
    qd[[0, -1]] = 0.0
    return t, q, qd, (ts > ramp) & (ts < T - ramp)


def wipe(path, plane_error=0.0, mjcf_contact=False):
    """Follow `path` with the glass `plane_error` [m] closer to the arm than planned (negative: farther away). Returns
    per trajectory sample: normal force [N], and how far the glass pushes the arm back, without the blade spring [m].
    mjcf_contact: the soft rubber contact of the MJCF instead of arm_sim.CONTACT_SOLREF."""
    t, q, qd, _ = path
    sim = ArmSim(simlib.SCENE_XML, q[0])
    m, d = sim.m, sim.d
    if mjcf_contact:
        m.geom_solref[:] = mujoco.MjModel.from_xml_path(str(simlib.SCENE_XML)).geom_solref
    m.body("window").pos[0] -= plane_error
    motion, J, tcp = sim.start(t, q, qd), np.zeros((3, m.nv)), m.site("tool_tcp").id
    force, pushed = np.zeros(len(t)), np.zeros(len(t))
    for i in range(1, len(t)):
        f = []
        while motion.t < t[i] - 1e-9 and not motion.result:
            sim.step()
            f.append(sim.surface_force())
        force[i] = np.mean(f) if f else force[i - 1]
        mujoco.mj_jacSite(m, d, J, None, tcp)
        pushed[i] = -J[0, sim.dadr] @ (sim.q - sim.q_des)       # the glass normal is world -x
    return force, pushed


def plot(out, path, errors, forces, forces_mjcf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, _, _, on = path
    mm = np.asarray(errors) * 1e3
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), width_ratios=(1, 1.15))
    for ax in (a, b):
        ax.axhspan(*BAND, color="#2a9d5c", alpha=0.15, lw=0, label=f"wanted {BAND[0]:.0f}-{BAND[1]:.0f} N")
        ax.axhline(MAX_FORCE, color="#c0392b", lw=1.2, ls="--", label=f"stop at {MAX_FORCE:.0f} N")
        ax.grid(alpha=0.25), ax.set_ylabel("normal force [N]"), ax.set_ylim(-2, 62)
    f = np.array([x[on] for x in forces])
    a.fill_between(mm, f.min(1), f.max(1), color="#1f5fa8", alpha=0.3, lw=0, label="min-max along the lane")
    a.plot(mm, f.mean(1), "o-", color="#1f5fa8", label="mean along the lane")
    a.plot(mm, [x[on].mean() for x in forces_mjcf], "s:", color="#777777", ms=4, label="mean, soft rubber contact of the MJCF")
    a.set_xlabel("glass closer (+) or farther (-) than planned [mm]"), a.set_xticks(mm[::2])
    lo, hi = np.interp(BAND, f.mean(1), mm)
    a.set_title(f"Press {PRESS * 1e3:.0f} mm, {SPEED * 1e3:.0f} mm/s: {BAND[0]:.0f}-{BAND[1]:.0f} N only for errors of {lo:+.1f} to {hi:+.1f} mm")
    a.legend(fontsize=8.5, loc="upper left")
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(mm[::3])))
    for e, x, c in zip(mm[::3], forces[::3], colors, strict=True):
        b.plot(t, x, color=c, lw=1.5, label=f"{e:+.0f} mm")
    b.axvspan(t[on][0], t[on][-1], color="#000000", alpha=0.04, lw=0)
    b.set_xlabel("time [s] (grey: blade moving at full speed)"), b.set_title("Force along the lane")
    b.legend(fontsize=8.5, ncols=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "plane_error.png"
    path, errors = lane(), np.arange(-6, 7) * 1e-3
    on, runs = path[3], []
    print("error [mm]  static [N]  sliding mean / min / max [N]  arm pushed back [mm]  sliding, MJCF contact [N]")
    for e in errors:
        (f, pushed), (f2, _) = wipe(path, e), wipe(path, e, mjcf_contact=True)
        runs.append((f, f2))
        static = f[(path[0] > 2.3) & (path[0] <= 2.5)].mean()
        print(f"{e * 1e3:+9.0f} {static:11.1f} {f[on].mean():14.1f} / {f[on].min():.1f} / {f[on].max():.1f}"
              f" {np.abs(pushed[on]).max() * 1e3:18.2f} {f2[on].mean():22.1f}", flush=True)
    plot(out, path, errors, [r[0] for r in runs], [r[1] for r in runs])


if __name__ == "__main__":
    main()

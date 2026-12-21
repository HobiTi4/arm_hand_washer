"""Contact force monitor in MuJoCo: press the blade on the glass, estimate the normal force from the motor torques.

The estimate uses xarm7_tool.xml (the model the contact_monitor node loads), the truth is the glass contact force
of scene_window.xml. Checked: a perfect model, a wrong tool mass in the model, torque noise, and no contact.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "sim" / "xarm7_window_head"
sys.path.insert(0, str(SIM / "scripts"))
sys.path.insert(0, str(ROOT / "ros_ws" / "src" / "window_washer"))
import simlib  # noqa: E402
from window_washer.contact_force import ArmModel, normal_force  # noqa: E402

SCENE_XML = SIM / "mjcf" / "scene_window.xml"
TOOL_XML = SIM / "mjcf" / "xarm7_tool.xml"
DEPTHS_MM = (0.0, 3.0, 6.0, 9.0, 12.0)                              # TCP target behind the glass surface
R_PRESS = np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]])   # blade along world y, TCP z into the glass (+x)
TOOL_BODIES = ("tool", "blade")                                # tool + blade, the payload whose mass may be off
# torque noise per sample: 1 % of each motor's torque limit (0.8 ... 0.18 N*m), the order of a current-based estimate
NOISE_SIGMA = 0.01 * np.array([80, 80, 60, 48, 42, 24, 18])


def glass_normal_force(m, d):
    """Sum of the normal forces of all contacts with the glass [N]."""
    g, f, total = m.geom("glass").id, np.zeros(6), 0.0
    for i in range(d.ncon):
        if g in (d.contact[i].geom1, d.contact[i].geom2):
            mujoco.mj_contactForce(m, d, i, f)
            total += f[0]
    return total


def press(depth, height=1.30, settle_s=4.0):
    """Approach from 10 mm off the glass, press to `depth` [m] behind it (< 0: stop in front), settle under pd_gravity.

    Returns (m, d, q, tau_motor, true normal force).
    """
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    gx = m.body("window").pos[0]
    q_off, e1 = simlib.ik(m, d, "tool_tcp", np.array([gx - 0.010, 0.0, height]), R_PRESS)
    q_in, e2 = simlib.ik(m, d, "tool_tcp", np.array([gx + depth, 0.0, height]), R_PRESS, q0=q_off)
    assert max(e1, e2) < 1e-5
    d.qpos[:] = 0.0
    d.qpos[:7] = q_off
    mujoco.mj_forward(m, d)
    n_ramp, n = 500, int(settle_s / m.opt.timestep)
    for k in range(n):
        q_des = q_off + min(k / n_ramp, 1.0) * (q_in - q_off)
        d.ctrl[:7] = simlib.pd_gravity(m, d, q_des)
        mujoco.mj_step(m, d)
    # soft contacts let the pressed blade creep (~1e-3 rad/s): quasi-static, the joint damping torque is ~0.01 N*m
    assert np.abs(d.qvel[:7]).max() < 3e-3, "the arm did not settle"
    others = {m.geom(c.geom1).name for c in d.contact} | {m.geom(c.geom2).name for c in d.contact}
    assert others <= {"glass", "tool_rubber"}, f"unexpected contacts: {others}"
    return m, d, d.qpos[:7].copy(), d.qfrc_actuator[:7].copy(), glass_normal_force(m, d)


def scaled_tool_mass(scale):
    """ArmModel of xarm7_tool.xml with the tool + blade mass (and inertia) scaled: a wrong payload in the model."""
    mm = mujoco.MjModel.from_xml_path(str(TOOL_XML))
    for b in TOOL_BODIES:
        mm.body_mass[mm.body(b).id] *= scale
        mm.body_inertia[mm.body(b).id] *= scale
    return ArmModel(mm)


@pytest.fixture(scope="module")
def pressed():
    return [press(z * 1e-3) for z in DEPTHS_MM]


def evaluate(pressed, n_noise=400, seed=0):
    """Per press depth: true and estimated normal force [N] for the perfect model, +-20 % tool mass and torque noise.

    `*_vert`: the estimated vertical force (TCP y, along the glass), where a wrong payload weight shows up.
    `noise_std`: one sample; averaging n samples divides it by sqrt(n) (the noise is zero-mean, the estimate linear).
    """
    rng = np.random.default_rng(seed)
    perfect, heavy, light = ArmModel(str(TOOL_XML)), scaled_tool_mass(1.2), scaled_tool_mass(0.8)
    rows = []
    for (_, _, q, tau, f_true), depth in zip(pressed, DEPTHS_MM, strict=True):
        w, wh, wl = perfect.wrench(q, tau), heavy.wrench(q, tau), light.wrench(q, tau)
        noisy = [normal_force(perfect.wrench(q, tau + rng.normal(0.0, NOISE_SIGMA))) for _ in range(n_noise)]
        rows.append(dict(depth_mm=depth, true=f_true, perfect=normal_force(w), mass_p20=normal_force(wh),
                         mass_m20=normal_force(wl), perfect_vert=w[1], mass_p20_vert=wh[1], mass_m20_vert=wl[1],
                         noise_mean=float(np.mean(noisy)), noise_std=float(np.std(noisy))))
    return rows


def test_estimate_matches_the_contact_force(pressed, out_dir):
    rows = evaluate(pressed)
    print("\ndepth[mm] true[N] perfect mass+20% mass-20% | vertical: perfect mass+20% mass-20% | noise mean, std")
    for r in rows:
        print(f"{r['depth_mm']:8.1f} {r['true']:7.2f} {r['perfect']:7.2f} {r['mass_p20']:8.2f} {r['mass_m20']:8.2f} |"
              f" {r['perfect_vert']:15.2f} {r['mass_p20_vert']:8.2f} {r['mass_m20_vert']:8.2f} |"
              f" {r['noise_mean']:6.2f}, {r['noise_std']:.2f}")
    np.save(out_dir / "contact_force_sim.npy", rows, allow_pickle=True)
    true = np.array([r["true"] for r in rows])
    assert true[-1] > 18.0 and np.all(np.diff(true) > 0), "deeper press must push harder"
    for r in rows:
        # perfect model: exact up to the settling of the soft contact (~1 %, far below the ~5 N noise of real currents)
        assert abs(r["perfect"] - r["true"]) < 0.1 + 0.01 * r["true"]
        assert abs(r["perfect_vert"]) < 0.5 * r["true"] + 0.05                 # friction only, no slipping
        for k in ("mass_p20", "mass_m20"):
            # payload weight is vertical: it barely touches the normal force on a vertical window, it biases
            # the vertical force by ~20 % of the tool + blade weight (0.48 kg * 9.81 * 0.2 = 0.94 N)
            assert abs(r[k] - r["true"]) < 0.3
            assert 0.5 < abs(r[k + "_vert"] - r["perfect_vert"]) < 1.5
        assert abs(r["noise_mean"] - r["true"]) < 1.5 and 1.0 < r["noise_std"] < 10.0


def test_no_contact_estimates_zero():
    _, d, q, tau, f_true = press(-0.030)                       # stops 30 mm in front of the glass
    assert d.ncon == 0 and f_true == 0.0
    w = ArmModel(str(TOOL_XML)).wrench(q, tau)
    assert np.abs(w[:3]).max() < 0.05

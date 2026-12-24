"""Contact force monitor in MuJoCo: press the blade on the glass, estimate the normal force from the motor torques.

The estimate uses xarm7_tool.xml (the model the contact_monitor node loads), the truth is the glass contact force
of scene_window.xml. Checked: a perfect model, a wrong tool mass in the model, torque noise, no contact, and zeroing with
the blade on the glass.
"""
import generate
import mujoco
import numpy as np
import pytest
import simlib
from helpers import press
from window_washer.contact_force import MAX_ZEROED_FORCE, ArmModel, normal_force, torque_offset

DEPTHS_MM = (0.0, 3.0, 6.0, 9.0, 12.0)                         # TCP target behind the glass surface
TOOL_BODIES = ("tool", "blade")                                # tool + blade, the payload whose mass may be off
# torque noise per sample: 1 % of each motor's torque limit (0.8 ... 0.18 N*m), the order of a current-based estimate
NOISE_SIGMA = 0.01 * np.array(generate.TAU_LIMIT)


def scaled_tool_mass(scale):
    """ArmModel of xarm7_tool.xml with the tool + blade mass (and inertia) scaled: a wrong payload in the model."""
    mm = mujoco.MjModel.from_xml_path(str(simlib.TOOL_XML))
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
    perfect, heavy, light = ArmModel(str(simlib.TOOL_XML)), scaled_tool_mass(1.2), scaled_tool_mass(0.8)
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


def test_moving_arm_without_contact_estimates_zero():
    """Free motion at wiping speed: the motor torques (MuJoCo inverse dynamics) hold no contact force."""
    m = mujoco.MjModel.from_xml_path(str(simlib.TOOL_XML))
    d = mujoco.MjData(m)
    d.qpos[:7] = simlib.WORK_Q
    mujoco.mj_forward(m, d)
    J = np.zeros((6, m.nv))
    mujoco.mj_jacSite(m, d, J[:3], J[3:], m.site("tool_tcp").id)
    qd = np.linalg.pinv(J[:, :7]) @ [0, 0, -0.2, 0, 0, 0]       # TCP straight down at 200 mm/s
    d.qvel[:7], d.qacc[:] = qd, 0.0                            # constant speed
    mujoco.mj_inverse(m, d)
    w = ArmModel(str(simlib.TOOL_XML)).wrench(simlib.WORK_Q, d.qfrc_inverse[:7], qd)
    assert np.abs(w[:3]).max() < 0.05


def test_no_contact_estimates_zero():
    _, d, q, tau, f_true = press(-0.030)                       # stops 30 mm in front of the glass
    assert d.ncon == 0 and f_true == 0.0
    w = ArmModel(str(simlib.TOOL_XML)).wrench(q, tau)
    assert np.abs(w[:3]).max() < 0.05


def test_zeroing_does_not_hide_a_pressed_blade(pressed):
    """Zeroed at home, then again next to the glass: accepted in the air, refused when the blade already presses on it."""
    rng = np.random.default_rng(0)
    model, home_q = ArmModel(str(simlib.TOOL_XML)), np.array([-0.62, -0.63, -0.44, 1.36, 1.08, 1.35, -0.69])
    bias = 0.02 * np.array(generate.TAU_LIMIT) * [1, -1, 1, -1, 1, 1, -1]

    def samples(q, tau):
        return np.tile(q, (150, 1)), tau + bias + rng.normal(0.0, NOISE_SIGMA, (150, 7))

    home = torque_offset(model, *samples(home_q, model.evaluate(home_q)[0]))
    _, _, q, tau, _ = press(-0.030)
    assert np.allclose(torque_offset(model, *samples(q, tau), home), bias, atol=0.3)
    refused = [f_true for _, _, _, _, f_true in pressed if f_true > MAX_ZEROED_FORCE + 2.0]
    assert len(refused) >= 2
    for _, _, q, tau, f_true in pressed:
        if f_true in refused:
            with pytest.raises(ValueError, match="touching"):
                torque_offset(model, *samples(q, tau), home)

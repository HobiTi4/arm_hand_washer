"""safety.Watchdog on a lane wiped in MuJoCo (no ROS): joint states and forces as the arm would report them, i.e. the
force estimated by contact_force from joint torques with 1 % noise.

The arm is a stiff position servo here, like the real one (with simlib.pd_gravity the blade presses too softly).
"""
import mujoco
import numpy as np
import simlib
from example_lanes import WINDOW, make_lane
from helpers import glass_normal_force
from test_safety import KIN, LIMITS
from window_washer.contact_force import ArmModel
from window_washer.safety import TICK, Watchdog

KP = 20.0 * np.array([800, 800, 600, 500, 300, 200, 100])
KD = 6.0 * np.array([60, 60, 45, 40, 20, 15, 8])


def wipe(lane, glass_closer=0.0, rate=100.0):
    """Runs the lane with the glass `glass_closer` metres nearer than /window says -> (Watchdog, true forces)."""
    m, d = simlib.load_scene()
    motor_limit = m.actuator_ctrlrange[:7, 1].copy()
    m.body("window").pos[0] -= glass_closer
    m.actuator_ctrllimited[:7] = 0
    m.dof_damping[:7] += KD                                  # the servo damping, integrated implicitly to stay stable
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    d.qpos[:7] = lane.q[0]
    mujoco.mj_forward(m, d)
    estimate, rng, dog = ArmModel(simlib.TOOL_XML), np.random.default_rng(0), Watchdog(LIMITS, KIN)
    dog.on_window(WINDOW)
    dog.on_state("LANE: 0")
    speeds = np.gradient(lane.q, lane.t, axis=0)
    path = lambda a, s: np.array([np.interp(s, lane.t, x) for x in a.T])
    forces = []
    for k in range(int(lane.t[-1] / m.opt.timestep)):
        d.ctrl[:7] = KP * (path(lane.q, d.time) - d.qpos[:7]) + KD * path(speeds, d.time) + d.qfrc_bias[:7]
        mujoco.mj_step(m, d)
        if k % round(1 / rate / m.opt.timestep) == 0:
            torque = d.qfrc_actuator[:7] - KD * d.qvel[:7] + rng.normal(0, 0.01 * motor_limit)
            dog.on_force(d.time, estimate.wrench(d.qpos[:7], torque, d.qvel[:7])[2])
            dog.on_joints(d.time, d.time, d.qpos[:7] + rng.normal(0, 1e-4, 7), d.qvel[:7].copy())
            forces.append(glass_normal_force(m, d))
        if k % round(TICK / m.opt.timestep) == 0:
            dog.on_tick()
    return dog, np.array(forces)


def test_normal_wiping_raises_no_alarm():
    dog, forces = wipe(make_lane(-0.255, v_bottom=0.2))
    print(f"true force up to {forces.max():.1f} N")
    assert 10 < forces.max() < 25
    assert dog.alarm is None


def test_glass_closer_than_measured_stops_the_arm():
    dog, forces = wipe(make_lane(-0.255, v_bottom=0.2), glass_closer=0.008)
    print(f"true force up to {forces.max():.1f} N, alarm: {dog.alarm}")
    assert forces.max() > LIMITS.max_contact_force
    assert "contact force" in dog.alarm

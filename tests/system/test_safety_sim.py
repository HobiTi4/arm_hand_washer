"""safety.Watchdog on lanes wiped in MuJoCo (arm_sim, no ROS): joint states and forces as the arm would report them, i.e.
the force estimated by contact_force from the motor torques with 1 % noise. An alarm stops the arm 20 ms later."""
import numpy as np
import pytest
import simlib
from example_lanes import WINDOW, make_lane
from test_safety import KIN, LIMITS
from window_washer.arm_sim import ArmSim
from window_washer.contact_force import ArmModel
from window_washer.safety import TICK, Watchdog, lane_velocities
from window_washer.window import Window

LANE = make_lane(-0.255, v_bottom=0.2)


def wipe(glass_closer=0.0, velocities=True, cancel_at=np.inf):
    """Runs LANE with the glass `glass_closer` metres nearer than /window says -> (alarm, true forces)."""
    sim = ArmSim(simlib.SCENE_XML, LANE.q[0])
    sim.m.body("window").pos[0] -= glass_closer
    noise = 0.01 * sim.m.actuator_forcerange[sim.act, 1]
    estimate, rng, dog = ArmModel(simlib.TOOL_XML), np.random.default_rng(0), Watchdog(LIMITS, KIN)
    dog.on_window(Window(WINDOW.position, WINDOW.rotation, WINDOW.width, WINDOW.height))
    dog.on_state("WAIT_CONFIRM: press_depth=0.0050")
    dog.on_force(0.0, 0.0)
    dog.on_state("LANE: 0")
    sim.start(LANE.t, LANE.q, lane_velocities(LANE.t, LANE.q) if velocities else None)
    h, forces, stop_at = sim.m.opt.timestep, [], np.inf
    for k in range(int(LANE.t[-1] / h)):
        now = k * h
        if now >= min(cancel_at, stop_at):
            sim.stop("cancelled")
            cancel_at = stop_at = np.inf
        sim.step()
        if k % round(0.01 / h) == 0:
            dog.on_force(now, estimate.wrench(sim.q, sim.effort + rng.normal(0, noise), sim.qd)[2])
            dog.on_joints(now, now, sim.q + rng.normal(0, 1e-4, 7), sim.qd)
            forces.append(sim.surface_force())
        if k % round(TICK / h) == 0:
            dog.on_tick()
        if dog.alarm and sim.motion and stop_at == np.inf:
            stop_at = now + 0.02
    return dog.alarm, np.array(forces)


@pytest.mark.parametrize("case", [{}, {"velocities": False}, {"cancel_at": 7.0}], ids=["clean", "no velocities", "abrupt cancel"])
def test_normal_wiping_raises_no_alarm(case):
    alarm, forces = wipe(**case)
    print(f"true force up to {forces.max():.1f} N")
    assert 15 < forces.max() < 25
    assert alarm is None


def test_glass_closer_than_measured_stops_the_arm():
    alarm, forces = wipe(glass_closer=0.008)
    print(f"true force up to {forces.max():.1f} N, alarm: {alarm}")
    assert "contact force" in alarm
    assert LIMITS.max_contact_force < forces.max() < 45

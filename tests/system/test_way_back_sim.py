"""After a stop with too much force, in MuJoCo (no ROS): the arm stands with the blade pressed too hard and the only way out is the
way back. safety.Watchdog must let it go, with the force still over the limit at its start, and the force must only fall."""
import numpy as np
import simlib
from example_lanes import WINDOW, make_lane
from make_scene import make_scene
from test_safety import KIN, LIMITS
from window_washer.arm_sim import ArmSim
from window_washer.contact_force import ArmModel
from window_washer.kinematics import ArmKinematics
from window_washer.safety import BACK_OFF_MARGIN, TICK, Watchdog, blade_depth, check_retreat
from window_washer.simple_paths import straight_back
from window_washer.topics import BACK_OFF


def test_way_back_from_an_overload(tmp_path):
    lane = make_lane(-0.255, v_bottom=0.2)
    scene = make_scene(tmp_path, distance=WINDOW.position[0] - 0.008)                   # the glass is 8 mm closer than /window says
    sim, estimate, dog = ArmSim(scene.mjcf, lane.q[0]), ArmModel(simlib.TOOL_XML), Watchdog(LIMITS, KIN)
    dog.on_window(WINDOW)
    now, true = 0.0, []

    def run(seconds, until_alarm=False):
        nonlocal now
        for _ in range(int(seconds / 0.01)):
            true.append(sim.run(round(0.01 / sim.m.opt.timestep)))
            now += 0.01
            dog.on_force(now, estimate.wrench(sim.q, sim.effort, sim.qd)[2])
            dog.on_joints(now, now, sim.q.copy(), sim.qd.copy())
            if round(now / 0.01) % round(TICK / 0.01) == 0:
                dog.on_tick()
            if until_alarm and dog.alarm:
                return

    dog.on_state("LANE: 0")
    sim.start(lane.t, lane.q, np.gradient(lane.q, lane.t, axis=0))
    run(lane.t[-1], until_alarm=True)
    assert "contact force" in dog.alarm
    sim.stop("alarm")
    dog.on_state(f"STOPPED: {dog.alarm}")
    run(1.0)
    held = true[-1]
    assert held > LIMITS.max_contact_force                                              # it holds, and presses on

    gap = -blade_depth(WINDOW, *KIN.fk(sim.q)[:2])
    t, q = straight_back(WINDOW, sim.q.copy(), ArmKinematics(sim.m), 0.05 - gap)
    assert check_retreat(t, q, WINDOW, LIMITS, KIN) == []
    dog.on_state(f"TRANSFER: {BACK_OFF}")
    begin = len(true)
    sim.start(t, q, np.gradient(q, t, axis=0))
    run(t[-1] + 0.5)
    back = np.array(true[begin:])
    print(f"\npressed with {held:.0f} N, on the way back at most {back.max():.1f} N, off the glass after "
          f"{0.01 * np.count_nonzero(back > 0):.1f} s, alarm: {dog.alarm}")
    assert dog.alarm is None and back.max() < BACK_OFF_MARGIN * held and back[-1] == 0

    dog.on_state("STOPPED: again")                                                      # without the detail it would be stopped again
    dog.on_state("TRANSFER")
    for _ in range(20):
        now += 0.01
        dog.on_force(now, held)
    assert "contact force" in dog.alarm

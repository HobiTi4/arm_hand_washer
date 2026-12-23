"""The simulated arm: trajectory interpolation, the stiff servo on the glass, stopping and tolerances."""
import numpy as np
import pytest
import simlib
import yaml
from plane_error import LANE_TOP_Q, ROS_PKG, lane
from window_washer.arm_sim import GOAL_VIOLATED, PATH_VIOLATED, SUCCEEDED, ArmSim, JointPath

HOME_Q = np.array(yaml.safe_load((ROS_PKG / "config" / "poc.yaml").read_text())["/**"]["ros__parameters"]["home_q"])


@pytest.fixture(scope="module")
def press():
    """The start of a lane: 2 s from 10 mm off the glass to the 5 mm press, 0.5 s of rest."""
    t, q, qd, _ = lane(v_top=0.48, v_bottom=0.40)
    on = t <= 2.5
    qd[on][-1] = 0.0
    return t[on], q[on], qd[on]


def run(sim, motion, until=np.inf):
    while not motion.result and motion.t < until:
        sim.step()
    return motion.result


def test_paths_are_interpolated_as_joint_trajectory_controller_does():
    t = np.array([0.0, 0.5, 2.0])
    f = [lambda x: 1 + 2 * x - x**2 + 0.3 * x**3 - 0.1 * x**4 + 0.02 * x**5,
         lambda x: 2 - 2 * x + 0.9 * x**2 - 0.4 * x**3 + 0.1 * x**4, lambda x: -2 + 1.8 * x - 1.2 * x**2 + 0.4 * x**3]
    q, qd, qdd = (np.repeat(g(t)[:, None], 7, axis=1) for g in f)
    quintic, cubic, linear = JointPath(t, q, qd, qdd), JointPath(t, q, qd), JointPath(t, q)
    for x in (0.2, 0.7, 1.9):
        assert np.allclose(quintic.sample(x), [[f[0](x)] * 7, [f[1](x)] * 7])          # reproduces a 5th order polynomial
    for path in (quintic, cubic):
        for ti, qi, vi in zip(t[:2], q, qd, strict=False):
            assert np.allclose(path.sample(ti + 1e-9), [qi, vi], atol=1e-6)
    assert np.allclose(linear.sample(0.25), [(q[0] + q[1]) / 2, (q[1] - q[0]) / 0.5])
    for x, i in ((-1.0, 0), (9.0, -1)):                                                 # stands still outside
        assert np.allclose(cubic.sample(x), [q[i], np.zeros(7)])


def test_a_5_mm_press_gives_20_n_through_the_stiff_servo(press):
    t, q, qd = press
    sim = ArmSim(simlib.SCENE_XML, q[0])
    assert sim.surface_force() == 0.0
    assert np.allclose(sim.effort, sim.d.qfrc_bias[:7], atol=0.01)                      # right before the first step
    assert run(sim, sim.start(t, q, qd)) == SUCCEEDED
    assert 18.0 < sim.surface_force() < 22.0                    # 4000 N/m x 5 mm; simlib.pd_gravity gives ~5 N here
    J, limits = np.zeros((3, sim.m.nv)), sim.m.actuator_ctrlrange[:7, 1]
    simlib.mujoco.mj_jacSite(sim.m, sim.d, J, None, sim.m.site("tool_tcp").id)
    assert np.linalg.norm(J[:, sim.dadr] @ (sim.q - sim.q_des)) < 0.3e-3                # TCP deflection
    assert (np.abs(sim.effort) <= limits).all() and np.abs(sim.qd).max() < 1e-3         # still, no chatter
    assert sim.unexpected_contacts() == []


def test_stop_holds_the_present_position():
    sim = ArmSim(simlib.SCENE_XML, HOME_Q)
    motion = sim.start([1.0], [HOME_Q + 0.2])                  # one point: from the present setpoint, linear
    assert run(sim, motion, until=0.5) == ""
    q = sim.q
    assert np.allclose(q, HOME_Q + 0.1, atol=5e-3)
    sim.stop("cancelled")
    assert motion.result == "cancelled"
    for _ in range(300):
        sim.step()
    assert np.abs(sim.q - q).max() < 5e-3 and np.abs(sim.qd).max() < 1e-3


@pytest.mark.parametrize("elapsed, t", [(1.0, [2.0]), (-1.0, [0.0])])
def test_a_stamped_trajectory_starts_from_the_present_position(elapsed, t):
    """Started 1 s ago with its only point 1 s ahead, or starting in 1 s with its point: both ramp over 1 s, no jump."""
    sim, goal = ArmSim(simlib.SCENE_XML, HOME_Q), HOME_Q + 0.2
    motion, speed = sim.start(t, [goal], elapsed=elapsed), 0.0
    for _ in range(500):
        sim.step()
        speed = max(speed, np.abs(sim.qd).max())
    assert np.allclose(sim.q, HOME_Q + 0.1, atol=5e-3) and speed < 0.6             # a jump: 3-5 rad/s
    assert run(sim, motion) == SUCCEEDED and np.allclose(sim.q, goal, atol=0.01)


def test_the_force_of_a_light_press_has_no_gaps():
    """Sliding with ~8 N the contact is off in single 1 ms steps; the mean over 10 ms, which the node publishes, is not."""
    t, q, qd, on = lane(v_top=0.48, v_bottom=0.40)
    sim = ArmSim(simlib.SCENE_XML, q[0])
    sim.m.body("window").pos[0] += 0.003                        # a 2 mm press instead of 5 mm
    motion = sim.start(t, q, qd)
    run(sim, motion, until=t[on][0])
    force = [sim.run(10) for _ in range(int((t[on][-1] - t[on][0]) * 100))]
    assert 6.0 < min(force) and max(force) < 11.0


def test_a_new_trajectory_replaces_the_running_one():
    sim = ArmSim(simlib.SCENE_XML, HOME_Q)
    first = sim.start([1.0], [HOME_Q + 0.2])
    run(sim, first, until=0.5)
    second = sim.start([1.0], [HOME_Q])
    assert first.result.startswith("replaced") and run(sim, second) == SUCCEEDED
    assert np.allclose(sim.q, HOME_Q, atol=0.01)


def test_tolerance_violations_end_the_motion():
    sim = ArmSim(simlib.SCENE_XML, HOME_Q)
    jump = HOME_Q + np.array([0, 0, 0, 0, 0, 1.2, 0])          # at once: farther than the path tolerance of 1 rad
    assert run(sim, sim.start([0.0, 1.0], [jump, jump])) == PATH_VIOLATED
    q = sim.q                                                   # and the arm stays there, it does not go on to the setpoint
    sim.run(1000)
    assert np.abs(sim.q - q).max() < 5e-3
    sim = ArmSim(simlib.SCENE_XML, HOME_Q)
    beyond = HOME_Q.copy()
    beyond[1] = sim.m.joint("joint2").range[0] - 0.05           # behind the joint limit: never reached
    motion = sim.start([2.0], [beyond])
    assert run(sim, motion) == GOAL_VIOLATED and motion.t > 2.5


def test_contacts_other_than_the_blade_are_reported():
    with pytest.raises(ValueError, match="stand"):
        ArmSim(simlib.SCENE_XML, np.zeros(7))                   # in the zero pose the blade hits the stand
    with pytest.raises(ValueError, match="blade on the surface"):
        ArmSim(simlib.SCENE_XML, LANE_TOP_Q)

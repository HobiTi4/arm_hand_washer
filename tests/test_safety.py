"""window_washer.safety: a good plan and a clean run pass, every single fault is caught with its own reason."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import simlib
import yaml
from example_lanes import DRY_STARTS, PRESS_STARTS, VIAS, WINDOW, make_lane, make_plan, make_transfer
from window_washer import safety, topics
from window_washer.safety import Limits, SafetyModel, Watchdog, check_plan, check_transfer, check_window, lane_velocities
from window_washer.topics import LANE, TRANSFER, format_state
from window_washer.window import matrix_from_quat_xyzw

POC = Path(__file__).resolve().parents[1] / "ros_ws" / "src" / "window_washer" / "config" / "poc.yaml"
PARAMS = yaml.safe_load(POC.read_text())["/**"]["ros__parameters"]
LIMITS = Limits(**{name: PARAMS[name] for name in Limits.__dataclass_fields__})
KIN = SafetyModel(simlib.TOOL_XML)


@pytest.fixture(scope="module")
def plan():
    return make_plan(0.005)


def turned(window, axis, deg):
    """The window turned about one of its own axes."""
    q = np.r_[np.sin(np.radians(deg) / 2) * np.eye(3)[axis], np.cos(np.radians(deg) / 2)]
    return replace(window, rotation=window.rotation @ matrix_from_quat_xyzw(q))


# ---------------------------------------------------------------------------------------------------- check_window
def test_scene_window_is_plausible():
    assert check_window(WINDOW) == []
    assert check_window(turned(turned(WINDOW, 0, 10), 1, 15)) == []


@pytest.mark.parametrize("window, reason", [
    (replace(WINDOW, width=0.1), "width"), (replace(WINDOW, height=5.0), "height"),
    (replace(WINDOW, position=np.array([2.0, 0, 0.45])), "from the arm axis"),
    (replace(WINDOW, position=np.array([0.1, 0, 0.45])), "from the arm axis"),
    (turned(WINDOW, 1, 180), "normal does not point towards the robot"),
    (turned(WINDOW, 0, 45), "tilted by 45 deg"),
    (replace(WINDOW, frame_id="camera_link"), "not in link_base")])
def test_implausible_window(window, reason, plan):
    problems = check_window(window)
    assert len(problems) == 1 and reason in problems[0]
    assert check_plan(replace(plan, window=window), LIMITS, KIN) == problems


# ------------------------------------------------------------------------------------------------------ check_plan
@pytest.mark.parametrize("press_depth", [0.005, 0.0, -0.05])
def test_good_plans_pass(press_depth):
    assert check_plan(make_plan(press_depth, retract_speed=0.03), LIMITS, KIN) == []                  # only the way in is slow


def edit(lane, **changes):
    """The lane with changed arrays: name=function(copy of the array)."""
    new = {}
    for name, change in changes.items():
        a = np.array(getattr(lane, name))
        b = change(a)
        new[name] = a if b is None else b
    return replace(lane, **new)


def keep(lane, index):
    return replace(lane, t=lane.t[index] - lane.t[index][0], q=lane.q[index], wiping=lane.wiping[index])


def nan_at(i):
    def change(a):
        a[i] = np.nan
    return change


def swap_time(t):
    t[100], t[101] = t[101], t[100]


def same_time(t):
    t[101] = t[100]


@pytest.mark.parametrize("fault, reason", [
    (lambda ln: edit(ln, q=lambda q: q + 2 * np.pi * np.eye(7)[6]), "joint7 at 8."),              # same TCP, one turn off
    (lambda ln: keep(ln, np.r_[:150, 180:len(ln.t)]), "jumps by"),
    (lambda ln: edit(ln, t=lambda t: t / 3), "rad/s"),
    (lambda ln: make_lane(ln.u, speed=0.055), "is faster than 0.05 m/s"),
    (lambda ln: make_lane(ln.u, approach_speed=0.03), "towards the surface at 0.03"),
    (lambda ln: make_lane(ln.u, press_depth=0.0065), "blade 6.5 mm behind the surface"),
    (lambda ln: edit(ln, q=nan_at((40, 2))), "not finite"), (lambda ln: edit(ln, t=nan_at(-1)), "not finite"),
    (lambda ln: edit(ln, t=swap_time), "time does not increase"), (lambda ln: edit(ln, t=same_time), "time does not increase"),
    (lambda ln: edit(ln, t=lambda t: t + 1), "time does not increase"),
    (lambda ln: edit(ln, q=lambda q: q[:-1]), "are not (n,), (n, 7) and (n, 7)"), (lambda ln: keep(ln, slice(0, 1)), "are not (n,), (n, 7) and (n, 7)"),
    (lambda ln: keep(ln, slice(12, None)), "the start is not 10 mm off"),
    (lambda ln: edit(ln, wiping=lambda w: ~w), "wiping is not one stretch"),
    (lambda ln: edit(ln, wiping=lambda w: w[1:]), "wiping is not one bool per sample"),
    (lambda ln: replace(ln, u=ln.u + 0.02), "20 mm off the lane"), (lambda ln: replace(ln, v_bottom=-0.45), "30 mm off the lane"),
    (lambda ln: replace(ln, u=np.nan), "off the lane")])
def test_every_fault_of_a_lane_is_found(plan, fault, reason):
    bad = replace(plan, lanes=(plan.lanes[0], replace(fault(plan.lanes[1]), number=2, total=3), plan.lanes[2]))
    problems = check_plan(bad, LIMITS, KIN)
    assert any(p.startswith("lane 2 of 3 from the left: ") and reason in p for p in problems), problems
    assert all(p.startswith("lane 2 of 3 from the left: ") for p in problems)


def test_lane_starts_and_ends_at_rest():
    t = np.arange(4.0)
    assert np.allclose(lane_velocities(t, 0.1 * t[:, None] * np.ones(7))[:, 0], [0, 0.1, 0.1, 0])


def test_faults_of_the_whole_plan(plan):
    reasons = lambda **changes: " | ".join(check_plan(replace(plan, **changes), LIMITS, KIN))
    assert "no lanes" in reasons(lanes=())
    assert "press depth 9.0 mm is more than 6.0 mm" in reasons(press_depth=0.009)
    assert "press depth" in reasons(press_depth=float("nan"))
    assert "5.0 mm behind the surface" in reasons(press_depth=-0.05)                # a dry run that would press
    assert "mm over the edge" in reasons(window=replace(WINDOW, width=0.7))         # the lane sticks out at the side
    assert "mm over the edge" in reasons(window=replace(WINDOW, height=0.9))        # ... and at top and bottom
    assert "behind the surface" in reasons(window=turned(WINDOW, 1, 2))             # one end of the blade digs in
    assert "arm or the tool holder" in reasons(window=replace(WINDOW, position=WINDOW.position - [0.03, 0, 0]))


def test_path_between_the_samples_is_checked(plan, monkeypatch):
    """About 12 cm between samples: every sample is right, but the cubic between them goes 2.4 mm deeper."""
    monkeypatch.setattr(safety, "MAX_JOINT_STEP", 1.0)
    lane = plan.lanes[1]
    on = np.flatnonzero(lane.wiping)
    coarse = keep(lane, np.r_[:on[0] + 1, on[0] + 30:on[-1]:30, on[-1]:len(lane.t)])
    tcp, blade, _ = KIN.path(coarse.q)
    assert safety.blade_depth(WINDOW, tcp, blade).max() < 0.0051
    assert "blade 7.4 mm behind the surface" in " ".join(check_plan(replace(plan, lanes=(coarse,)), LIMITS, KIN))


# -------------------------------------------------------------------------------------------------- check_transfer
def legs(plan, i):
    """The two transfers from lane i to lane i + 1, around the glass."""
    a, b = plan.lanes[i:i + 2]
    via = np.array(VIAS[a.u, b.u])
    return make_transfer(a.q[-1], via), make_transfer(via, b.q[0])


def test_transfers(plan):
    for i in (0, 1):
        for t, q in legs(plan, i):
            assert check_transfer(t, q, lane_velocities(t, q), WINDOW, LIMITS, KIN) == []
    t, q = legs(plan, 0)[0]
    problems = lambda t, q: " | ".join(check_transfer(t, q, lane_velocities(t, q), WINDOW, LIMITS, KIN))
    assert "is faster than 0.05 m/s" in problems(t / 1.3, q)
    turn = np.repeat(q[:1], 11, axis=0)
    turn[:, 6] += np.linspace(0, 1, 11)                                      # the blade turns about the flange axis ...
    assert "joint7 at 1.00 rad/s" in problems(np.linspace(0, 1, 11), turn)
    # Straight in the joints from lane to lane the tool goes through the glass
    through = problems(*make_transfer(plan.lanes[0].q[-1], plan.lanes[1].q[0]))
    assert "the blade is 287 mm behind the surface" in through and "tool holder is 245 mm behind" in through
    q[3, 3] = np.nan
    assert problems(t, q) == "not finite"


def test_transfer_keeps_the_distance_it_is_asked_for(plan):
    t, q = legs(plan, 0)[0]
    tcp, blade, _ = KIN.path(q)
    gap = -safety.blade_depth(WINDOW, tcp, blade).max()
    check = lambda clearance: check_transfer(t, q, lane_velocities(t, q), WINDOW, LIMITS, KIN, clearance)
    assert check(gap - 0.001) == []
    assert f"not {1000 * (gap + 0.001):.0f} mm off it" in " | ".join(check(gap + 0.001))


def test_transfer_is_checked_with_the_velocities_the_controller_gets(plan):
    """The controller plays a cubic through positions and velocities: right points with wrong velocities make it jerk."""
    t, q = legs(plan, 0)[0]
    i = np.r_[0:len(t) - 1:5, len(t) - 1]                                    # a point about every 0.6 s, as from MoveIt
    t, q = t[i], q[i]
    qd = lane_velocities(t, q)
    assert check_transfer(t, q, qd, WINDOW, LIMITS, KIN) == []
    for wrong in (5 * qd, 2 * qd, -qd):
        assert "is faster than 0.05 m/s" in " ".join(check_transfer(t, q, wrong, WINDOW, LIMITS, KIN))
    assert "joint1 at 0.60 rad/s" in check_transfer(t, q, qd + 0.6 * (t == t[9])[:, None] * np.eye(7)[0] - qd * (t == t[9])[:, None],
                                                    WINDOW, LIMITS, KIN)[0]
    assert "are not (n,), (n, 7) and (n, 7)" in check_transfer(t, q, qd[:-1], WINDOW, LIMITS, KIN)[0]
    qd[4, 4] = np.nan
    assert check_transfer(t, q, qd, WINDOW, LIMITS, KIN) == ["not finite"]


def test_transfer_is_checked_between_its_points(plan):
    """All points are right here, what the controller does between them is not."""
    lane = plan.lanes[0]
    q0, q1 = lane.q[0], lane.q[3]                                            # 2 cm off the surface, and a little closer
    inwards = 0.03 * (q1 - q0) / np.linalg.norm(KIN.fk(q1)[0] - KIN.fk(q0)[0])               # the TCP at 30 mm/s
    still, qd = np.array([q0, q0, q0]), np.array([0 * inwards, inwards, 0 * inwards])
    assert check_transfer([0, 5, 10], still, 0 * qd, WINDOW, LIMITS, KIN) == []
    assert "the blade is" in " ".join(check_transfer([0, 5, 10], still, qd, WINDOW, LIMITS, KIN))
    turn = np.array([q0, q0 + 0.19 * np.eye(7)[6]])                          # 0.38 rad/s on average, 0.57 in the middle
    assert "joint7 at 0.57 rad/s" in " ".join(check_transfer([0, 0.5], turn, 0 * turn, WINDOW, LIMITS, KIN))


def test_transfer_with_a_link_in_the_glass_is_refused():
    """link6 is 13 mm behind the glass here, its joint centre 6 cm in front."""
    q = np.tile([-3.0263, -1.6988, 0.7682, 2.7482, 0.0872, 1.6782, -0.0434], (2, 1))
    assert ("glass", "link6") in simlib.contacts(*simlib.load_scene(self_collisions=True), q[0])
    assert "the arm or the tool holder" in " ".join(check_transfer([0, 1], q, 0 * q, WINDOW, LIMITS, KIN))


# -------------------------------------------------------------------------------------------------------- Watchdog
class Run:
    """Feeds a Watchdog like the node does, on a simulated clock: a confirmed run with this press depth."""

    def __init__(self, state="LANE: 0", press_depth=0.005, rate=100.0):
        self.dog, self.now, self.dt, self.next_tick = Watchdog(LIMITS, KIN), 100.0, 1 / rate, 0.0
        self.dog.on_window(WINDOW)
        self.dog.on_state(f"WAIT_CONFIRM: press_depth={press_depth:.4f} coverage=0.900 notes=")
        self.dog.on_force(self.now, 0.0)
        self.dog.on_state(state)

    @property
    def alarm(self):
        return self.dog.alarm

    def step(self, q=None, force=0.0, qd=None, stamp=None):
        """One period: q, force = None if the message does not come."""
        self.now += self.dt
        if q is not None:
            self.dog.on_joints(self.now, self.now if stamp is None else stamp, q, qd)
        if force is not None:
            self.dog.on_force(self.now, force)
        if self.now >= self.next_tick:
            self.dog.on_tick()
            self.next_tick = self.now + safety.TICK
        return self.alarm

    def follow(self, t, q, force=lambda s: 0.0, speed=1.0, noise=None, clock=lambda s: 0.0):
        """The joint path t, q as the arm would report it, until its end or an alarm. clock(s): how far the clock of the
        time stamps is off at second s of the path."""
        for s in np.arange(0, t[-1] / speed, self.dt) * speed:
            x = np.array([np.interp(s, t, qj) for qj in q.T])
            if self.step(x if noise is None else x + noise.normal(0, 1e-4, 7), force(s), stamp=self.now + self.dt + clock(s)):
                break
        return self.alarm


@pytest.mark.parametrize("rate", [100.0, 25.0])
def test_clean_run_raises_no_alarm(plan, rate):
    """Three pressed lanes and the transfers between them at the default speeds, with sensor noise."""
    rng, run = np.random.default_rng(0), Run("WAIT_CONFIRM: press_depth=0.0050 coverage=0.700 notes=", rate=rate)
    for i, lane in enumerate(plan.lanes):
        run.dog.on_state(format_state(LANE, i))
        on = lane.t[lane.wiping]
        assert run.follow(lane.t, lane.q, lambda s, on=on: (20.0 if on[0] < s < on[-1] else 0.0) + rng.normal(0, 5), noise=rng) is None
        run.dog.on_state(TRANSFER)
        if i < 2:
            for t, q in legs(plan, i):
                run.dog.on_window(replace(WINDOW, position=WINDOW.position + rng.normal(0, 0.001, 3)))
                assert run.follow(t, q, lambda s: rng.normal(0, 5), noise=rng) is None
    assert run.now > 100 + 300                         # five minutes of motion


def off_glass():
    """The approach pose of a lane, 2 cm off the glass."""
    return np.array(PRESS_STARTS[-0.255])


def test_force_alarm():
    run = Run()
    for _ in range(200):
        assert run.step(off_glass(), 34.0) is None                           # below the limit
    pulled = Run()
    for _ in range(100):
        pulled.step(off_glass(), -60.0)
    assert "contact force -60 N, limit 35 N" in pulled.alarm


@pytest.mark.parametrize("rate, longest", [(150.0, 0.08), (100.0, 0.08), (25.0, 0.17)])
def test_force_spikes_are_ignored_and_an_overload_is_not(rate, longest):
    """The estimate as recorded on the simulated servo: 20 N with 5 N of noise, and for one sample up to +-350 N when a
    trajectory without velocities changes its speed or a motion is cancelled. Then a real overload of 60 N."""
    rng, took = np.random.default_rng(0), []
    for _ in range(30):
        run = Run(rate=rate)
        for k in range(int(4 * rate)):
            spike = rng.choice([-350, -200, 130, 150]) if k % int(0.5 * rate) == 0 else 0.0
            assert run.step(off_glass(), 20.0 + rng.normal(0, 5) + spike) is None
        start = run.now
        while not run.step(off_glass(), 60.0 + rng.normal(0, 5)):
            pass
        took.append(run.now - start)
    print(f"{rate:.0f} Hz: a 60 N overload is reported after {np.mean(took):.3f} s, at most {max(took):.3f} s")
    assert "contact force" in run.alarm and max(took) < longest


def test_alarm_stays_until_the_run_has_stopped():
    run = Run()
    run.dog.raise_alarm("first")
    for state in ("LANE: 0", "TRANSFER"):                                    # nobody reacts, the cause is gone
        run.dog.on_state(state)
        for _ in range(300):
            run.step(off_glass(), 0.0)
        run.dog.raise_alarm("second")
        assert run.alarm == "first"
    run.dog.on_state("STOPPED: first")
    assert run.alarm is None
    run.dog.on_state("LANE: 0")                                              # a new run starts clean, and is watched again
    assert run.alarm is None and run.dog.force == 0.0
    for _ in range(60):
        run.step(off_glass(), 100.0)
    assert "contact force" in run.alarm


def test_no_force_data_stops_a_lane_with_contact_only():
    def alarm(confirm, state, seconds_of_force, bad=None):
        run = Run(confirm)
        run.dog.on_state(state)
        for i in range(300):
            run.step(np.array(DRY_STARTS[-0.255]), 0.0 if run.now < 100 + seconds_of_force else bad)
        return run.alarm

    contact, dry = "WAIT_CONFIRM: press_depth=0.0050 coverage=0.950 notes=", "WAIT_CONFIRM: press_depth=-0.0500 coverage=0.873 notes="
    assert not Watchdog(LIMITS, KIN).has_force                               # nothing came yet
    assert alarm(contact, "LANE: 0", 3) is None
    for seconds, bad in ((0, None), (1, None), (1, float("nan"))):           # never came, stops, turns into NaN
        assert "no force data" in alarm(contact, "LANE: 0", seconds, bad)
        assert "no force data" in alarm("WAIT_CONFIRM", "LANE: 0", seconds, bad)          # unknown depth: the safe side
        assert alarm(dry, "LANE: 0", seconds, bad) is None
        assert alarm(contact, "TRANSFER", seconds, bad) is None


def test_silence_alarm():
    run = Run()
    for _ in range(50):
        run.step(off_glass())
    last = run.now
    while not run.step():
        pass
    assert 0.25 <= run.now - last <= 0.4 and "no new joint states" in run.alarm


def test_held_up_process_is_no_silence():
    """After 2 s without CPU the timer runs first, the joint states that waited come after it."""
    run = Run()
    run.step(off_glass())
    run.now += 2.0
    run.dog.on_tick()
    for _ in range(100):
        assert run.step(off_glass()) is None


@pytest.mark.parametrize("fault", ["same stamp", "repeated position", "nan"])
def test_joint_states_that_say_nothing_count_as_silence(fault):
    run = Run()
    stamp = run.now
    for _ in range(100):
        if fault == "same stamp":
            run.step(off_glass(), stamp=stamp)
        elif fault == "nan":
            run.step(off_glass() * np.nan)
        else:                                          # what xarm_ros2 publishes when the arm no longer answers
            run.step(off_glass(), qd=np.full(7, 0.1))
    assert "no new joint states" in run.alarm


def test_arm_that_stands_still_is_no_silence():
    run = Run()
    for _ in range(200):
        assert run.step(off_glass(), qd=np.zeros(7)) is None


def test_speed_alarm(plan):
    lane = plan.lanes[0]
    assert Run().follow(lane.t, lane.q, speed=1.2) is None                   # 48 mm/s
    assert "limit 0.05 m/s" in Run().follow(lane.t, lane.q, speed=1.4)
    assert "limit 0.05 m/s" in Run("TRANSFER").follow(*legs(plan, 0)[0], speed=1.4)


def middle(plan):
    """0.6 s in the middle of a lane, at the full 40 mm/s."""
    lane = plan.lanes[0]
    t = np.linspace(0, 0.6, 61)
    return t, np.column_stack([np.interp(lane.t[-1] / 2 + t, lane.t, x) for x in lane.q.T])


CLOCKS = {"right": lambda s: 0.0, "+3.2 s": lambda s: 3.2 * (s > 0.3), "-0.5 s": lambda s: -0.5 * (s > 0.3), "-0.05 s": lambda s: -0.05 * (s > 0.3),
          "one stamp +3.2 s": lambda s: 3.2 * (0.295 < s < 0.305), "one stamp -0.5 s": lambda s: -0.5 * (0.295 < s < 0.305)}


@pytest.mark.parametrize("clock", CLOCKS)
def test_a_step_of_the_clock_changes_nothing(plan, clock):
    """The wall clock, and with it the time stamps, may jump by seconds (WSL sets it every 30 s)."""
    t, q = middle(plan)
    run = Run()
    assert run.follow(t, q, clock=CLOCKS[clock]) is None                     # no false alarm, neither for speed ...
    offset = CLOCKS[clock](t[-1])
    for _ in range(100):                                                     # ... nor for silence
        assert run.step(q[-1], stamp=run.now + run.dt + offset) is None
    # an overspeed that begins together with the step is seen as early as without it
    seen = {}
    for name in ("right", clock):
        run = Run()
        run.follow(np.r_[t[:31], t[30] + (t[31:] - t[30]) / 1.75], q, clock=CLOCKS[name])          # 70 mm/s from 0.3 s on
        assert "TCP at" in run.alarm
        seen[name] = run.now - 100.3
    assert seen[clock] <= seen["right"] + 0.021 and seen["right"] < 0.1


@pytest.mark.parametrize("set_clock", [False, True], ids=["steady clock", "clock set all the time"])
def test_late_joint_states_are_no_overspeed(plan, set_clock):
    """On a busy computer the messages arrive up to 40 ms late, now and then 0.13 or 0.2 s, and those that waited behind
    them in a burst; the queue holds 10, older ones are lost. Their stamps are right."""
    lane, rng = plan.lanes[0], np.random.default_rng(0)
    dog = Run().dog
    now = 0.0
    for k, sent in enumerate(np.arange(0, lane.t[-1], 0.01)):
        late = [0.13, 0.2][k // 100 % 2] if k % 100 == 50 else rng.choice([0.0, 0.002, 0.04], p=[0.6, 0.3, 0.1])
        if sent < now - 100 - 0.1:
            continue                                                         # lost
        now = max(now, 100 + sent + late)
        # the clock of the stamps as on a WSL machine, but every 0.7 s instead of every 30: back by 0.45 s, forward by 3.2 s
        clock = 2.75 * (sent // 0.7) - 0.45 * (sent % 0.7 > 0.6) if set_clock else 0.0
        dog.on_joints(now, 100 + sent + clock, np.array([np.interp(sent, lane.t, x) for x in lane.q.T]))
        assert dog.alarm is None


def test_elbow_that_swings_while_the_tcp_stands_still(plan):
    """Motion within the null space of the TCP: 0.8 rad/s in a joint, but the TCP far below its limit."""
    m, d = simlib.load_scene()
    q, path = np.array(PARAMS["home_q"]), []
    for _ in range(60):
        path.append(q)
        J = np.zeros((6, m.nv))
        d.qpos[:7] = q
        simlib.mujoco.mj_forward(m, d)
        simlib.mujoco.mj_jacSite(m, d, J[:3], J[3:], m.site("tool_tcp").id)
        swing = np.linalg.svd(J[:, :7])[2][-1]
        q = q + 0.008 * swing / np.abs(swing).max() * np.sign(swing[np.abs(swing).argmax()])
    path = np.array(path)
    assert np.linalg.norm(np.diff(KIN.path(path)[0], axis=0), axis=1).max() / 0.01 < 0.02
    t = 0.01 * np.arange(60)
    assert "rad/s, limit 0.5 rad/s" in Run("TRANSFER").follow(t, path)
    assert Run("TRANSFER").follow(t / 0.5, path) is None                     # half as fast: allowed


def test_depth_alarm(plan):
    deep = make_lane(-0.255, press_depth=0.012)
    alarm = Run("LANE: 0", 0.006).follow(deep.t, deep.q)
    assert "blade 9." in alarm and "limit 9.0 mm" in alarm
    assert "limit 9.0 mm" in Run("LANE: 0", 0.05).follow(deep.t, deep.q)                 # never beyond max_press_depth
    assert Run().follow(plan.lanes[0].t, plan.lanes[0].q) is None


def test_dry_run_that_comes_closer_than_confirmed(plan):
    dry, pressed = make_lane(-0.255, press_depth=-0.05, v_bottom=0.2), plan.lanes[0]
    assert Run("LANE: 0", -0.05).follow(dry.t, dry.q) is None
    assert "limit -47.0 mm" in Run("LANE: 0", -0.05).follow(pressed.t, pressed.q)
    assert "limit -57.0 mm" in Run("LANE: 0", -0.06).follow(dry.t, dry.q)


def test_transfer_that_touches_the_surface(plan):
    lane = plan.lanes[0]
    for depth in (-0.05, 0.005):
        run = Run("TRANSFER", depth)
        assert "blade 0." in run.follow(lane.t, lane.q) and "limit 0.0 mm" in run.alarm


def test_arm_can_back_off_after_a_stop_on_the_surface(plan):
    """The blade is left 5 mm deep with 45 N on it: the next transfer may go out, but neither deeper nor press harder."""
    lane = plan.lanes[0]
    off = lane.t >= lane.t[lane.wiping][-1]
    t, q = lane.t[off] - lane.t[off][0], lane.q[off]
    rng, force = np.random.default_rng(0), lambda s: 45 * max(1 - 1.5 * s / t[-1], 0) + rng.normal(0, 4)
    assert Run("TRANSFER").follow(t, q, force) is None
    assert "contact force" in Run("TRANSFER").follow(t, q, lambda s: 45 + 40 * s)
    assert "contact force" in Run("LANE: 0").follow(t, q, force)             # in a lane the limit is the limit
    half = len(t) // 2                                                       # 1 cm out, then in again
    assert "behind the surface" in Run("TRANSFER").follow(t[:2 * half], np.vstack([q[:half], q[:half][::-1]]))


def test_window_alarm():
    moved = lambda dx: replace(WINDOW, position=WINDOW.position + [dx, 0, 0])
    run = Run()
    run.dog.on_window(moved(0.009))
    assert run.alarm is None
    run.dog.on_window(moved(0.012))
    assert "a corner moved by 12 mm" in run.alarm
    assert run.dog.window is WINDOW                                          # still watched against the first one
    for window, reason in ((turned(WINDOW, 1, 2), "a corner moved by 14 mm"), (replace(WINDOW, kind="board"), "window -> board"),
                           (turned(WINDOW, 1, 180), "normal does not point")):
        run = Run("TRANSFER")
        run.dog.on_window(window)
        assert reason in run.alarm
    # looking for the surface: it may change, and the arm is watched against the latest one
    run = Run("SEARCHING")
    run.dog.on_window(moved(0.2))
    assert run.alarm is None and run.dog.window.position[0] == pytest.approx(0.95)
    run.dog.on_state("TRANSFER")
    run.dog.on_window(WINDOW)
    assert "a corner moved by 200 mm" in run.alarm


def test_watched_exactly_while_the_arm_may_move():
    def alarm_in(state):
        dog = Watchdog(LIMITS, KIN)
        if state is not None:
            dog.on_state(state)
        for i in range(50):
            dog.on_window(replace(WINDOW, width=0.8 + 0.1 * (i % 2)))
            dog.on_tick()
            dog.on_force(i * safety.TICK, 100.0)
        return dog.alarm

    for state in (None, topics.IDLE, topics.PLANNING, "WAIT_CONFIRM: press_depth 5 mm", topics.DONE, "STOPPED: LANE: 2"):
        assert alarm_in(state) is None
    for state in ("LANE: 2", "TRANSFER", "SEARCHING: view 1"):
        assert alarm_in(state)


def test_limits_must_be_plausible():
    for name, in_mm in (("max_press_depth", 6.0), ("max_tcp_speed", 50.0), ("max_approach_speed", 20.0), ("max_joint_speed", 30.0),
                        ("max_contact_force", 35000.0), ("max_window_jump", 10.0)):
        for value in (0.0, -1.0, float("nan"), in_mm):
            with pytest.raises(ValueError, match=f"{name} must be > 0 and at most"):
                replace(LIMITS, **{name: value})

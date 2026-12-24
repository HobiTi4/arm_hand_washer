"""The wiping scenario on fake hardware with MoveIt, a whiteboard of one lane 0.8 m away and the blade 3 cm off it: refusals while parts are
missing, stops in every phase, and a complete run after them. Rules without an arm: ros_ws/src/window_washer/test."""
import os
import signal
import subprocess
import time

import numpy as np
import pytest
from make_scene import make_scene
from scenario_rig import HOME, Rig, node_command
from window_washer.run_log import parse_plan
from window_washer.safety import SafetyModel, blade_depth
from window_washer.topics import STOP_TOPIC, WAIT_CONFIRM
from window_washer.window import Window

DEPTH = -0.03                   # closer than executor.NEAR: after a stop in a lane the arm has to go back first


@pytest.fixture
def rig(ros, out_dir):
    r = Rig(ros, out_dir / "wipe_scenario.log")
    try:
        yield r
    finally:
        r.close()
        if r.joints:
            t, q = zip(*r.joints, strict=True)
            np.savez(out_dir / "wipe_scenario.npz", t=t, q=np.array(q), state_t=[t for t, _ in r.states], state=[s for _, s in r.states])


# GitHub's machines stand still for 0.3-0.4 s now and then, and the arm then stops, as it should: too shaky for CI
@pytest.mark.skipif(not os.environ.get("FULL_SCENARIO"), reason="off in CI, run it with FULL_SCENARIO=1")
def test_refusals_stops_and_a_complete_run(rig, tmp_path, out_dir):
    import simlib
    scene = make_scene(tmp_path, "board", distance=0.8, width=0.29, height=0.3)     # one lane; a window that narrow leaves no air to its frame
    window, kin = Window.from_yaml(scene.window), SafetyModel(simlib.TOOL_XML)

    def gaps(since, until=np.inf):
        """Distance of the blade from the surface over the joint states of that time."""
        q = [q for t, q in list(rig.joints) if since <= t <= until]
        tcp, blade, _ = kin.path(q)
        return -blade_depth(window, tcp, blade)

    # --- parts that are missing are named one by one, and nothing moves
    rig.run("arm", ["ros2", "launch", "window_washer_description", "fake_moveit.launch.py", "show_rviz:=false"])
    rig.run("scenario", node_command("wipe_scenario", scene_file=scene.surroundings, press_depth=DEPTH))
    rig.bring_home()
    still = time.monotonic()
    rig.wait_for("IDLE", 30)
    rig.refused("must come from exactly one node, not 0")
    rig.run("window", node_command("window_source", window_file=scene.window))
    rig.wait_until(lambda: rig.node.count_publishers("/window") == 1)
    rig.refused("safety_monitor does not run")
    rig.run("safety", node_command("safety_monitor"))
    rig.wait_until(lambda: rig.node.count_publishers(STOP_TOPIC) >= 2)                  # the operator's and the monitor's
    rig.refused("is not in MoveIt's scene")
    rig.run("objects", node_command("scene_objects", scene_file=scene.surroundings))
    (controller,) = pids("controller_manager/ros2_control_node")
    os.kill(controller, signal.SIGSTOP)
    time.sleep(0.5)
    rig.refused("no joint states")
    os.kill(controller, signal.SIGCONT)
    assert rig.moved_since(still) < 1e-6

    # --- a stop while it plans
    rig.start_when_ready()
    rig.wait_for("PLANNING", 5)
    time.sleep(0.3)
    took = [rig.stopped_after("stop while planning")]
    ok, message = rig.call("/wipe/start")
    assert not ok and "stop while planning" in message
    rig.reset()
    assert rig.wait_for("IDLE", 1)

    # --- a stop in a transfer
    rig.start()
    plan = parse_plan(rig.wait_for(WAIT_CONFIRM, 60).partition(": ")[2])
    assert plan["press_depth"] == DEPTH and plan["coverage"] > 0.65
    assert rig.moved_since(still) < 1e-6                                                # planning never moves the arm
    rig.start()
    rig.wait_until(lambda: np.abs(rig.q - HOME).max() > 0.1, 60)
    assert rig.states[-1][1] == "TRANSFER" and "TRANSFER: planning, the arm will move by itself" in [s for _, s in rig.states]
    t = time.monotonic()
    took.append(rig.stopped_after("stop in a transfer"))
    rest = [rig.rest_after(t)]
    rig.reset()

    # --- a stop in a lane; the next motion goes straight back
    rig.start()
    rig.wait_for(WAIT_CONFIRM, 60)
    rig.start()
    rig.wait_for("LANE: 0", 150)
    time.sleep(1.5)
    t = time.monotonic()
    took.append(rig.stopped_after("stop in a lane"))
    rest.append(rig.rest_after(t))
    held = rig.q
    near = gaps(time.monotonic() - 0.2)[-1]
    assert near == pytest.approx(-DEPTH, abs=0.002)
    rig.reset()
    rig.start()
    rig.wait_for(WAIT_CONFIRM, 60)
    assert np.abs(rig.q - held).max() < 1e-6                                            # neither reset nor planning moved it
    t = time.monotonic()
    rig.start()
    rig.wait_until(lambda: gaps(time.monotonic() - 0.2)[-1] > 0.049, 20)
    tcp, _, _ = kin.path([q for s, q in list(rig.joints) if s > t])
    way = tcp - tcp[0]
    sideways = np.linalg.norm(way - np.outer(way @ window.normal, window.normal), axis=1)
    assert np.all(sideways[way @ window.normal < 0.018] < 0.001) and np.diff(gaps(t))[:10].min() > -1e-4

    # --- and this run goes on to its end
    rig.wait_for("DONE", 300)
    assert np.abs(rig.q - HOME).max() < 0.011
    states = [s for _, s in rig.states]
    last = states[len(states) - 1 - states[::-1].index("PLANNING"):]
    lanes = [s for s in last if s.startswith("LANE")]
    short = [s if s.startswith("LANE") else s.split(":")[0] for s in last]
    changes = [s for before, s in zip([""] + short, short, strict=False) if s != before and s != WAIT_CONFIRM]
    assert changes == ["PLANNING", *(x for s in lanes for x in ("TRANSFER", s)), "TRANSFER", "DONE"] and len(lanes) == 1
    begin = rig.states[len(states) - len(last)][0]
    for (t0, state), (t1, _) in zip(rig.states[-len(last):-1], rig.states[-len(last) + 1:], strict=True):
        closest = gaps(t0, t1).min()                                                    # a transfer may come 7 mm closer than a lane
        assert closest > -DEPTH - (0.001 if state.startswith("LANE") else 0.0075), f"{state}: {1000 * closest:.1f} mm"
    print(f"\nSTOPPED after {np.round(took, 3)} s (planning, transfer, lane), arm at rest after {np.round(rest, 3)} s; "
          f"coverage {plan['coverage']:.2f}, run of {rig.states[-1][0] - begin:.0f} s")
    assert max(took) < 0.5 and max(rest) < 0.5


def pids(executable):
    return [int(p) for p in subprocess.run(["pgrep", "-f", f"lib/{executable}"], capture_output=True, text=True).stdout.split()]

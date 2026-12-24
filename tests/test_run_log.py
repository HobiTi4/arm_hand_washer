"""A recorded run survives a crash of the recorder, and the TCP poses in it are in link_base."""
import numpy as np
import simlib
from window_washer.run_log import RunWriter, format_plan, load_run, parse_plan, steady_time
from window_washer.window import Window

WINDOW = Window.from_yaml(simlib.WINDOW_SIM)


def write(folder, n=50):
    run = RunWriter(folder, WINDOW, {"wipe_speed": 0.05}, "2026-12-24 01:00:00")
    run.event(-3.0, "WAIT_CONFIRM: press_depth=0.005")
    run.event(0.0, "LANE: 2")
    for i in range(n):
        run.add(0.01 * i, simlib.WORK_Q + 0.001 * i, tau=np.arange(7.0))
        run.add_force("force_true", 0.01 * i, float(i))
    return run


def check(info, data, n=50):
    assert info["plan"]["press_depth"] == 0.005 and info["parameters"] == {"wipe_speed": 0.05}
    assert info["window"]["width"] == WINDOW.width and [t for t, _ in info["events"]] == [-3.0, 0.0]
    assert {k: v.shape for k, v in data.items()} == dict(
        t=(n,), stamp=(n,), lane=(n,), q=(n, 7), qd=(n, 7), tau=(n, 7), tcp_pos=(n, 3), tcp_rot=(n, 3, 3), force_est=(n,), force_true=(n,))
    assert data["lane"].dtype.kind == "i" and np.all(data["lane"] == 2)
    assert np.allclose(data["t"], 0.01 * np.arange(n)) and np.allclose(data["q"][-1], simlib.WORK_Q + 0.001 * (n - 1))
    assert np.allclose(data["force_true"], np.arange(n)) and np.allclose(data["tau"], np.arange(7.0))
    assert np.isnan(data["qd"]).all() and np.isnan(data["force_est"]).all()                # unknown stays unknown


def test_finished_run(tmp_path):
    run = write(tmp_path / "run")
    run.finish("STOPPED", ["force 40 N"], simlib.TOOL_XML)
    info, data = load_run(tmp_path / "run", simlib.TOOL_XML)
    check(info, data)
    assert info["result"] == "STOPPED" and info["reasons"] == ["force 40 N"]
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["run.json", "run.npz"]


def test_killed_recorder_loses_nothing(tmp_path):
    run = write(tmp_path / "run")                              # never finished and never closed
    run.raw["joints"].write(b"half a row")
    info, data = load_run(tmp_path / "run", simlib.TOOL_XML)
    check(info, data)
    assert info["result"] == "INTERRUPTED" and info["reasons"]


def test_tcp_pose_is_the_one_of_the_scene_in_link_base(tmp_path):
    write(tmp_path / "run", 1).finish("DONE", [], simlib.TOOL_XML)
    _, data = load_run(tmp_path / "run", simlib.TOOL_XML)
    m, d = simlib.load_scene()
    d.qpos[:7] = simlib.WORK_Q
    simlib.mujoco.mj_kinematics(m, d)
    base, tcp = d.body("link_base"), d.site("tool_tcp")
    R = base.xmat.reshape(3, 3)
    assert np.allclose(data["tcp_pos"][0], R.T @ (tcp.xpos - base.xpos), atol=1e-6)
    assert np.allclose(data["tcp_rot"][0], R.T @ tcp.xmat.reshape(3, 3), atol=1e-6)


def test_streams_are_joined_by_time_not_by_order_of_arrival(tmp_path):
    run = RunWriter(tmp_path / "run", WINDOW)
    for t, text in [(0.0, "SEARCHING"), (1.0, "WAIT_CONFIRM: x"), (2.0, "TRANSFER"), (3.0, "LANE: 1"), (3.5, "/wipe/stop: force"), (4.0, "STOPPED: force")]:
        run.event(t, text)
    run.add_force("force_est", 3.0, 7.0)
    for t in [2.5, 0.5, 1.5, 3.05, 3.7, 4.5]:            # all handled late: after the last state, not in order
        run.add(t, simlib.WORK_Q)
    run.finish("STOPPED", [], simlib.TOOL_XML)
    _, data = load_run(tmp_path / "run", simlib.TOOL_XML)
    assert data["t"].tolist() == [0.5, 1.5, 2.5, 3.05, 3.7, 4.5]           # also 1.5, while the arm had to wait
    assert data["lane"].tolist() == [-1, -1, -1, 1, 1, -1]
    assert np.array_equal(data["force_est"], [np.nan, np.nan, np.nan, 7.0, np.nan, np.nan], equal_nan=True)     # 3.7: too old


def test_steps_of_the_wall_clock_do_not_reach_the_record(tmp_path):
    """The clock of the WSL machine steps by -0.43 s and 0.1 s later by +3.16 s, here in the middle of lane 1."""
    # both steps come while a joint sample is on its way
    wall = lambda steady: 1.8e9 + steady - 0.43 * (steady >= 3.003) + 3.16 * (steady >= 3.103)
    run, rng = RunWriter(tmp_path / "run", WINDOW), np.random.default_rng(0)
    messages = [(2.005, "LANE: 1"), (4.005, "TRANSFER"), *((t, None) for t in np.arange(1.5, 5.0, 0.01))]
    for made, text in sorted(((t, text) for t, text in messages), key=lambda m: m[0] + 0.05 * (m[1] is not None)):
        handled = made + (0.05 if text else rng.uniform(0.004, 0.008))         # the states come late
        t = steady_time(wall(made), wall(handled), handled)
        run.event(t, text) if text else run.add(t, simlib.WORK_Q + 0.1 * made, stamp=wall(made))
    run.finish("DONE", [], simlib.TOOL_XML)
    _, data = load_run(tmp_path / "run", simlib.TOOL_XML)
    true = (data["q"][:, 0] - simlib.WORK_Q[0]) / 0.1
    assert len(true) == 350 and np.all(np.diff(true) > 0)      # nothing lost, nothing out of order
    assert np.abs(data["t"] - true).max() < 0.01
    assert np.array_equal(data["lane"] == 1, (true > 2.005) & (true < 4.005))
    assert np.diff(data["stamp"]).min() < -0.3                 # the stamps show the steps


def test_plan_in_the_confirm_state():
    plan = parse_plan(format_plan(-0.05, 0.873, ["bottom 13 cm of lane 1 out of reach", "lane 2: too"]))
    assert plan == dict(press_depth=-0.05, coverage=0.873, notes="bottom 13 cm of lane 1 out of reach; lane 2: too")
    assert parse_plan("press_depth: 0.005, coverage 0.9") == dict(press_depth=0.005, coverage=None, notes="")
    assert parse_plan("") == dict(press_depth=None, coverage=None, notes="")

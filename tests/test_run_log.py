"""A recorded run survives a crash of the recorder, and the TCP poses in it are in link_base."""
import numpy as np
import simlib
from window_washer.run_log import RunWriter, format_plan, load_run, parse_plan
from window_washer.window import Window

WINDOW = Window.from_yaml(simlib.WINDOW_SIM)


def write(folder, n=50):
    run = RunWriter(folder, parse_plan("press_depth=0.005"), WINDOW, {"wipe_speed": 0.05}, "2026-12-24 01:00:00",
                    [(-3.0, "WAIT_CONFIRM: press_depth=0.005")])
    run.event(0.0, "LANE: 2")
    for i in range(n):
        run.add(0.01 * i, simlib.WORK_Q + 0.001 * i, tau=np.arange(7.0), force_true=float(i), lane=2)
    return run


def check(info, data, n=50):
    assert info["plan"]["press_depth"] == 0.005 and info["parameters"] == {"wipe_speed": 0.05}
    assert info["window"]["width"] == WINDOW.width and [t for t, _ in info["events"]] == [-3.0, 0.0]
    assert {k: v.shape for k, v in data.items()} == dict(
        t=(n,), lane=(n,), q=(n, 7), qd=(n, 7), tau=(n, 7), tcp_pos=(n, 3), tcp_rot=(n, 3, 3), force_est=(n,), force_true=(n,))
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
    run.raw.write(b"half a row")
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


def test_plan_in_the_confirm_state():
    plan = parse_plan(format_plan(-0.05, 0.873, ["bottom 13 cm of lane 1 out of reach", "lane 2: too"]))
    assert plan == dict(press_depth=-0.05, coverage=0.873, notes="bottom 13 cm of lane 1 out of reach; lane 2: too")
    assert parse_plan("press_depth: 0.005, coverage 0.9") == dict(press_depth=0.005, coverage=None, notes="")
    assert parse_plan("") == dict(press_depth=None, coverage=None, notes="")

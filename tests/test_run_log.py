"""A recorded run survives a crash of the recorder, and the TCP poses in it are in link_base."""
import numpy as np
import pytest
import simlib
from window_washer.run_log import RunWriter, is_active, load_run
from window_washer.window import Window

WINDOW = Window.from_yaml(simlib.WINDOW_SIM)


def write(folder, n=50):
    run = RunWriter(folder, 0.005, {"wipe_speed": 0.05}, WINDOW, "2026-12-24 01:00:00")
    run.event("wiping: lane 1")
    for i in range(n):
        run.add(0.01 * i, simlib.WORK_Q + 0.001 * i, tau=np.arange(7.0), force_true=float(i))
    return run


def check(info, data, n=50):
    assert info["press_depth"] == 0.005 and info["parameters"] == {"wipe_speed": 0.05}
    assert info["window"]["width"] == WINDOW.width and info["events"][0] == [0.0, "wiping: lane 1"]
    assert {k: v.shape for k, v in data.items()} == dict(
        t=(n,), q=(n, 7), qd=(n, 7), tau=(n, 7), tcp_pos=(n, 3), tcp_rot=(n, 3, 3), force_est=(n,), force_true=(n,))
    assert np.allclose(data["t"], 0.01 * np.arange(n)) and np.allclose(data["q"][-1], simlib.WORK_Q + 0.001 * (n - 1))
    assert np.allclose(data["force_true"], np.arange(n)) and np.allclose(data["tau"], np.arange(7.0))
    assert np.isnan(data["qd"]).all() and np.isnan(data["force_est"]).all()                # unknown stays unknown


def test_finished_run(tmp_path):
    run = write(tmp_path / "run")
    run.finish("stopped", ["force 40 N"], simlib.TOOL_XML)
    info, data = load_run(tmp_path / "run", simlib.TOOL_XML)
    check(info, data)
    assert info["result"] == "stopped" and info["reasons"] == ["force 40 N"]
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["run.json", "run.npz"]


def test_killed_recorder_loses_nothing(tmp_path):
    run = write(tmp_path / "run")                              # never finished and never closed
    run.raw.write(b"half a row")
    info, data = load_run(tmp_path / "run", simlib.TOOL_XML)
    check(info, data)
    assert info["result"] == "interrupted" and info["reasons"]


def test_tcp_pose_is_the_one_of_the_scene_in_link_base(tmp_path):
    write(tmp_path / "run", 1).finish("done", [], simlib.TOOL_XML)
    _, data = load_run(tmp_path / "run", simlib.TOOL_XML)
    m, d = simlib.load_scene()
    d.qpos[:7] = simlib.WORK_Q
    simlib.mujoco.mj_kinematics(m, d)
    base, tcp = d.body("link_base"), d.site("tool_tcp")
    R = base.xmat.reshape(3, 3)
    assert np.allclose(data["tcp_pos"][0], R.T @ (tcp.xpos - base.xpos), atol=1e-6)
    assert np.allclose(data["tcp_rot"][0], R.T @ tcp.xmat.reshape(3, 3), atol=1e-6)


@pytest.mark.parametrize("state, active", [
    ("", False), ("waiting: start service", False), ("Planned", False), ("done", False), ("stopped: force 40 N", False),
    ("wiping: lane 1", True), ("transfer", True), ("something new", True)])
def test_active_states(state, active):
    assert is_active(state) == active

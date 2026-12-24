"""A lane wiped in MuJoCo -> the recorded run -> run_report.py: page, numbers and GIF. /window is right, or wrong."""
import importlib.util
import json
import os
import subprocess
import sys

from helpers import lane_path
import numpy as np
from PIL import Image
import pytest
import run_report
import simlib
from window_washer.arm_sim import ArmSim
from window_washer.contact_force import ArmModel
from window_washer.run_log import RunWriter, format_plan, load_run
from window_washer.window import Window
from window_washer.window_error import apply_error

V_TOP, V_BOTTOM = 0.05, -0.15
AREA = 0.25 * (V_TOP - V_BOTTOM) / 0.8                         # share of the surface the lane covers


def record(folder, press_depth=0.005, **window_error):
    """The blade wipes 20 cm in the middle of the scene's window; the run knows the window with this error."""
    window = apply_error(Window.from_yaml(simlib.WINDOW_SIM), **window_error)
    t, q = zip(*lane_path(*simlib.load_scene(), window, 0.0, V_TOP, V_BOTTOM, press_depth, simlib.WORK_Q), strict=True)
    qd = np.gradient(q, t, axis=0)
    qd[[0, -1]] = 0.0
    run = RunWriter(folder, window, {"max_tcp_speed": 0.05, "max_contact_force": 35.0})
    run.event(0.0, f"WAIT_CONFIRM: {format_plan(press_depth, AREA)}")
    run.event(0.0, "LANE: 0")
    sim, arm = ArmSim(simlib.SCENE_XML, q[0]), ArmModel(str(simlib.TOOL_XML))
    sim.start(np.array(t), np.array(q), qd)
    for i in range(int(t[-1] / 0.01)):
        force = sim.run(10)
        run.add(0.01 * i, sim.q, sim.qd, sim.effort)
        run.add_force("force_est", 0.01 * i, arm.wrench(sim.q, sim.effort, sim.qd)[2])
        run.add_force("force_true", 0.01 * i, force)
    run.finish("DONE", [], simlib.TOOL_XML)
    return run.folder


@pytest.fixture(scope="module")
def run_folder(tmp_path_factory):
    return record(tmp_path_factory.mktemp("runs") / "one_lane")


def test_numbers_of_a_simulated_lane(run_folder):
    n, _ = run_report.analyse(*load_run(run_folder, simlib.TOOL_XML))
    assert n["problems"] == [] and n["cautions"] == []
    assert n["coverage"] == pytest.approx(AREA, abs=0.003)
    f = n["force"]                                             # 5 mm on 4000 N/m
    assert f["source"] == "simulated" and 17 < f["min"] <= f["mean"] <= f["max"] < 23
    assert n["max_tcp_speed_in_lanes"] == pytest.approx(0.05, abs=0.003)
    assert abs(n["centre_of_force"]) < 0.02 and n["max_depth_error"] < 0.001
    (lane,) = n["lanes"]
    assert lane["u"] == pytest.approx(0, abs=1e-3)
    assert (lane["v_top"], lane["v_bottom"]) == pytest.approx((V_TOP, V_BOTTOM), abs=5e-3)


def test_dry_run_on_the_glass_is_never_reported_as_clean(tmp_path):
    """/window is 55 mm behind the real glass: the "dry run 50 mm off the surface" wipes with ~20 N."""
    info, data = load_run(record(tmp_path / "run", press_depth=-0.05, normal_offset=-0.055), simlib.TOOL_XML)
    n, a = run_report.analyse(info, data)
    assert n["closest_blade_distance"] > 0.045                 # by the joint angles all is well
    assert n["problems"][0].startswith("THE BLADE TOUCHED THE SURFACE IN A DRY RUN: simulated force up to ")
    assert n["peak_force"] > 15 and (a["area"] == run_report.HIGH).any()
    data["force_true"][:] = np.nan                             # the real arm: only the estimate
    n, a = run_report.analyse(info, data)
    assert n["problems"][0].startswith("THE BLADE TOUCHED THE SURFACE IN A DRY RUN: estimated force up to ")
    assert n["peak_force"] > 15 and (a["area"] == run_report.HIGH).any()


def test_a_blade_that_presses_with_one_end_is_named(tmp_path):
    """/window turned by 0.7 deg about the vertical axis: all the force is at one end of the blade."""
    n, _ = run_report.analyse(*load_run(record(tmp_path / "run", tilt_deg=0.7, tilt_axis_deg=90.0), simlib.TOOL_XML))
    assert abs(n["centre_of_force"]) > 0.1
    assert any(p.startswith("the blade presses with one end") for p in n["problems"])


def test_command_line_writes_page_numbers_and_gif(run_folder, out_dir):
    if os.environ.get("CI") and importlib.util.find_spec("rclpy") is None:
        pytest.skip("the plain CI runner has no EGL; the ROS image has")
    out = subprocess.run([sys.executable, run_report.__file__, run_folder], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert json.loads((run_folder / "report.json").read_text())["result"] == "DONE"
    assert Image.open(run_folder / "report.png").size[0] == 1500
    gif = Image.open(run_folder / "run.gif")
    assert gif.n_frames > 30 and (run_folder / "run.gif").stat().st_size < 5e6
    blue = lambda: np.sum(np.asarray(gif.convert("RGB")).astype(int) @ [-1, 0, 1] > 80)
    before = blue()
    gif.seek(gif.n_frames - 1)
    assert blue() > before + 1000                              # the wiped area appears in the replay
    for name in ("report.png", "run.gif"):
        (out_dir / name).write_bytes((run_folder / name).read_bytes())

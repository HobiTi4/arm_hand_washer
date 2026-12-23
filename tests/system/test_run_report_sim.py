"""A lane wiped in MuJoCo -> the recorded run -> run_report.py: page, numbers and GIF."""
import importlib.util
import json
import os
import subprocess
import sys

from helpers import glass_normal_force, lane_path, run_path
import numpy as np
from PIL import Image
import pytest
import run_report
import simlib
from window_washer.contact_force import ArmModel
from window_washer.run_log import RunWriter, format_plan, load_run, parse_plan
from window_washer.window import Window

V_TOP, V_BOTTOM = 0.05, -0.15


@pytest.fixture(scope="module")
def run_folder(tmp_path_factory):
    """The blade wipes 20 cm in the middle of the scene window at the nominal 5 mm depth."""
    window = Window.from_yaml(simlib.WINDOW_SIM)
    m, d = simlib.load_scene()
    run = RunWriter(tmp_path_factory.mktemp("runs") / "one_lane", parse_plan(format_plan(0.005, 0.0625)), window, {"max_tcp_speed": 0.055})
    arm = ArmModel(str(simlib.TOOL_XML))

    def sample(t, d):
        q, qd, tau = d.qpos[:7].copy(), d.qvel[:7].copy(), d.qfrc_actuator[:7].copy()
        run.add(t, q, qd, tau)
        run.add_force("force_est", t, arm.wrench(q, tau, qd)[2])
        run.add_force("force_true", t, glass_normal_force(m, d))

    run.event(0.0, "LANE: 0")
    run_path(m, d, lane_path(m, d, window, 0.0, V_TOP, V_BOTTOM, 0.005, simlib.WORK_Q), sample)
    run.finish("DONE", [], simlib.TOOL_XML)
    return run.folder


def test_numbers_of_a_simulated_lane(run_folder):
    n, _ = run_report.analyse(*load_run(run_folder, simlib.TOOL_XML))
    assert n["problems"] == []
    # the swept rectangle; the blade already touches a little before the lane starts to move
    assert n["coverage"] == pytest.approx(0.25 * (V_TOP - V_BOTTOM) / 0.8, abs=0.003)
    f = n["force"]                                             # 5 mm on 4000 N/m plus the soft contact: a bit below 20 N
    assert f["source"] == "simulated" and 15 < f["min"] <= f["mean"] <= f["max"] < 20
    assert n["max_tcp_speed_in_lanes"] == pytest.approx(0.05, abs=0.003)
    (lane,) = n["lanes"]
    assert lane["u"] == pytest.approx(0, abs=1e-3)
    assert (lane["v_top"], lane["v_bottom"]) == pytest.approx((V_TOP, V_BOTTOM), abs=5e-3)


def test_command_line_writes_page_numbers_and_gif(run_folder, out_dir):
    if os.environ.get("CI") and importlib.util.find_spec("rclpy") is None:
        pytest.skip("the plain CI runner has no EGL; the ROS image has")
    out = subprocess.run([sys.executable, run_report.__file__, run_folder], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert json.loads((run_folder / "report.json").read_text())["result"] == "DONE"
    assert Image.open(run_folder / "report.png").size == (1500, 940)
    gif = Image.open(run_folder / "run.gif")
    assert gif.n_frames > 30 and (run_folder / "run.gif").stat().st_size < 5e6
    blue = lambda: np.sum(np.asarray(gif.convert("RGB")).astype(int) @ [-1, 0, 1] > 80)
    before = blue()
    gif.seek(gif.n_frames - 1)
    assert blue() > before + 1000                              # the wiped area appears in the replay
    for name in ("report.png", "run.gif"):
        (out_dir / name).write_bytes((run_folder / name).read_bytes())

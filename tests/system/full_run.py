#!/usr/bin/env python3
"""Complete wiping runs, driven as an operator does it: wipe.launch.py on the simulated arm, start, read the plan, start, wait
for DONE, Ctrl-C. run_recorder records them, run_report evaluates them.

    ARM_ROS_TIMEOUT=2400 tests/in_container.sh 'python3 tests/system/full_run.py ros_ws/log/full_run/window --press-depth -0.05 0.005'

makes a dry run and then a run with contact, 6-10 minutes each (the arm moves in real time). The folder gets scene/ (make_scene),
run.log (all nodes) and for every run <number>_report.png, .json and .gif. test_full_run.py does the same with small surfaces.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "sim" / "xarm7_window_head" / "scripts"), str(ROOT / "ros_ws" / "src" / "window_washer")]

from make_scene import make_scene  # noqa: E402
from run_report import TOOL_XML, analyse  # noqa: E402
from scenario_rig import HOME, Rig  # noqa: E402
from window_washer.run_log import load_run, states_at, window_from_dict  # noqa: E402
from window_washer.safety import SafetyModel  # noqa: E402
from window_washer.strokes import BLADE_LENGTH  # noqa: E402
from window_washer.topics import DONE, MEASURE, TRANSFER  # noqa: E402
from window_washer.window import Window  # noqa: E402

REPORT = ROOT / "sim" / "xarm7_window_head" / "scripts" / "run_report.py"
RECORDER_TAIL = 1.5             # [s] run_recorder writes a run 1 s after its end


class Run:
    """A recorded run. folder: of run_recorder, info and data: run_log.load_run, numbers: as in report.json, states: the texts
    of STATE_TOPIC without repetitions, transfer_gap: how close the blade came to the surface between the lanes [m]."""

    def __init__(self, folder):
        self.folder = folder
        self.info, self.data = load_run(folder, TOOL_XML)
        self.numbers, _ = analyse(self.info, self.data)
        texts = [text for _, text in self.info["events"] if not text.startswith("/")]
        self.states = [text for before, text in zip([""] + texts, texts, strict=False) if text != before]
        self.home_error = np.abs(self.data["q"][-1] - HOME).max()
        window, transfer = window_from_dict(self.info["window"]), states_at(self.info["events"], self.data["t"])[0] == TRANSFER
        half = BLADE_LENGTH / 2 * self.data["tcp_rot"][transfer][:, :, 0]
        ends = (self.data["tcp_pos"][transfer] + np.stack([half, -half]) - window.position) @ window.rotation
        beside = (np.abs(ends[..., :2]) > [window.width / 2 + 0.05, window.height / 2 + 0.05]).any(axis=2)
        self.transfer_gap = np.where(beside, np.inf, ends[..., 2]).min(initial=np.inf)

    def __str__(self):
        n, f = self.numbers, self.numbers["force"]
        force = "no force" if not f else (f"force mean {f['mean']:.1f}, {f['min']:.1f} to {f['max']:.1f} N, "
                                          f"{100 * f['share_in_band']:.0f} % of the lane time in 15-25 N")
        return (f"{n['result']} after {n['duration']:.0f} s, press depth {1000 * n['press_depth']:.0f} mm, {len(n['lanes'])} lanes, "
                f"coverage {n['coverage']:.3f} (plan {n['planned_coverage']:.3f}), {force}, peak {n['peak_force'] or 0:.1f} N, "
                f"TCP max {1000 * n['max_tcp_speed']:.0f} mm/s, blade at least {1000 * self.transfer_gap:.1f} mm off the "
                f"surface in the transfers, ends {self.home_error:.4f} rad from home_q; problems: {n['problems']}; plan notes: {n['plan_notes']}")


class Session:
    """A running wipe.launch.py on the simulated arm and its operator. out: folder for everything; scene: arguments of make_scene;
    launch_arguments: of wipe.launch.py. corner_waits: seconds the operator measures in each corner, with stop_at_corners:=true;
    corners: what he found, `distance` is what his ruler shows to the true surface [m], `moved` the motion of the joints [rad]."""

    def __init__(self, rclpy, out, scene, corner_waits=(), **launch_arguments):
        self.out, self.corner_waits, self.corners = Path(out).resolve(), corner_waits, []
        self.out.mkdir(parents=True, exist_ok=True)
        self.surface = Window.from_yaml(make_scene(self.out / "scene", **scene).window)
        arguments = dict(arm="mujoco", scene=self.out / "scene", rviz="false", **launch_arguments)
        self.rig, self.left = Rig(rclpy, self.out / "run.log"), None
        self.rig.run("launch", ["env", f"ROS_LOG_DIR={self.out / 'log'}", "ros2", "launch", "window_washer", "wipe.launch.py",
                                *(f"{k}:={v}" for k, v in arguments.items())])

    def wipe(self, press_depth=None, timeout=900.0):
        """One run from the first start to DONE; press_depth: changed before it, as the README says (needs a run before this
        one). AssertionError with the reason if it is refused or stops."""
        if press_depth is not None:
            answer = subprocess.run(["ros2", "param", "set", "--no-daemon", "--spin-time", "5", "/wipe_scenario", "press_depth",
                                     str(float(press_depth))], capture_output=True, text=True, timeout=30)
            assert "successful" in answer.stdout, answer.stdout + answer.stderr
        self.rig.start_when_ready(timeout=120)
        self.rig.wait_for("WAIT_CONFIRM", timeout)          # with the camera the arm searches first
        self.rig.start()
        try:
            waits = list(self.corner_waits)
            while waits and self.stop_or_done(timeout) != DONE:
                self.measure(waits.pop(0))
            self.rig.wait_for(DONE, timeout)
        finally:
            time.sleep(RECORDER_TAIL)

    def stop_or_done(self, timeout):
        """Wait until the arm stands in a corner to be measured or the run is over; returns which."""
        self.rig.wait_until(lambda: self.rig.state in (MEASURE, DONE), timeout)
        return self.rig.state

    def measure(self, seconds):
        """The operator with the ruler in a corner of the surface: the arm must stand still all the time, until he starts it again."""
        begin, text = time.monotonic(), self.rig.states[-1][1]
        time.sleep(seconds)
        assert self.rig.states[-1][1] == text, f"left {text} by itself: {self.rig.states[-1][1]}"
        times = [t for t, _ in list(self.rig.joints) if t >= begin]
        tcp, _, _ = SafetyModel(TOOL_XML).fk(self.rig.q)         # the middle of the rubber edge
        distance = (tcp - self.surface.position) @ self.surface.normal
        self.corners.append(dict(text=text, waited=time.monotonic() - begin, moved=float(self.rig.moved_since(begin)), distance=float(distance),
                                 longest_gap=float(np.diff(times).max())))
        self.rig.start()
        self.rig.wait_until(lambda: self.rig.state != MEASURE, 10)

    def close(self):
        """Ctrl-C. left: our processes that are still there when the launch has ended."""
        launch = self.rig.procs["launch"]
        if launch.poll() is None:
            os.killpg(launch.pid, signal.SIGINT)
        try:
            launch.wait(30)
        except subprocess.TimeoutExpired:
            pass
        out = subprocess.run(["pgrep", "-af", "ros2 launch|/lib/(window_washer|moveit|tf2_ros|robot_state|joint_state)"],
                             capture_output=True, text=True).stdout
        self.left = out.splitlines()
        self.rig.close()                                    # kills what is left

    @property
    def log(self):
        return (self.out / "run.log").read_text()

    def runs(self):
        """The recorded runs, the oldest first."""
        return [Run(p.parent) for p in sorted((self.out / "log" / "wipe_runs").glob("*/run.json"))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path, help="new folder")
    p.add_argument("--kind", choices=("window", "board"), default="window")
    p.add_argument("--width", type=float, default=0.8)
    p.add_argument("--height", type=float, default=1.0)
    p.add_argument("--distance", type=float, default=0.8)
    p.add_argument("--center-height", type=float, help="centre of the surface above the arm base; not given = as in the generated scene")
    p.add_argument("--press-depth", type=float, nargs="+", default=[-0.05], help="[m] one run for each; negative = dry run")
    p.add_argument("--window", choices=("sim", "manual", "camera"), default="sim", help="where /window comes from")
    p.add_argument("--segmentation", choices=("oracle", "onnx"), default="oracle", help="for --window camera")
    p.add_argument("--corner-waits", type=float, nargs="+", default=[], help="[s] for --launch stop_at_corners:=true, one for each corner")
    p.add_argument("--launch", nargs="+", default=[], metavar="NAME:=VALUE", help="more arguments of wipe.launch.py, e.g. manual_*")
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error(f"{a.out} is not empty")
    import rclpy
    rclpy.init()
    more = dict(x.split(":=", 1) for x in a.launch) | (dict(segmentation=a.segmentation) if a.window == "camera" else {})
    session = Session(rclpy, a.out, dict(kind=a.kind, width=a.width, height=a.height, distance=a.distance, center_height=a.center_height), window=a.window,
                      press_depth=a.press_depth[0], corner_waits=a.corner_waits, **more)
    try:
        for depth in [None, *a.press_depth[1:]]:
            session.wipe(depth)
    finally:
        session.close()
        for i, run in enumerate(session.runs(), 1):         # also a run that was stopped
            print(f"run {i}: {run}\n  {' > '.join(run.states)}", flush=True)
            subprocess.run([sys.executable, str(REPORT), str(run.folder)], check=True, stdout=subprocess.DEVNULL)
            for name in ("report.png", "report.json", "run.gif"):
                shutil.copy(run.folder / name, a.out / f"{i}_{name}")
        for c in session.corners:
            print(f"corner: waited {c['waited']:.1f} s, joints moved {c['moved']:.1e} rad, a ruler shows {1000 * c['distance']:.1f} mm; {c['text']}")
        print(f"collisions: {session.log.count('COLLISION')}, processes left: {session.left}")


if __name__ == "__main__":
    main()

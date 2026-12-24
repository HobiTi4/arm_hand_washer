"""arm_move: typed commands become checked paths, and the collision guard, on the joints and torques of the first real run."""
import json
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import mujoco
import numpy as np
import pytest
import simlib
from arm_guard import PLAN_GAP, STOP_GAP, Shapes, Watch
from arm_move import MAX_SPEED, Planner, _clean, samples
from window_washer.kinematics import ArmKinematics
from window_washer.safety import SafetyModel

ROOT = Path(__file__).parents[1]
HOME = np.radians([-36.1, -41.3, -35.0, 80.2, 57.3, 89.4, -37.8])
FOLDED = np.radians([-49.6, -55.5, 63.9, 9.1, 4.3, -52.0, -45.0])     # where the arm stopped itself (C22) on 24 Dec 2026


@pytest.fixture(scope="module")
def model():
    return SafetyModel(simlib.TOOL_XML)


@pytest.fixture
def planner(model):
    return Planner(ArmKinematics(simlib.TOOL_XML), model, {"start": np.degrees(HOME).tolist()}, Shapes(model, "gripper"))


@pytest.fixture(scope="module")
def run():
    with np.load(ROOT / "tests" / "data" / "first_real_run.npz") as f:
        return f["t"].astype(float), f["q"].astype(float), f["effort"].astype(float)


def test_one_joint_and_straight_lines(planner):
    (_, _, turn), (_, t, line), (_, _, back) = planner.plan(["speed 30", "j7 +10", "z -50   # down", "go start"], HOME)
    assert np.degrees(turn[-1] - HOME) == pytest.approx([0, 0, 0, 0, 0, 0, 10])
    flange = np.array([planner.flange(q) for q in line])
    assert flange[-1] - flange[0] == pytest.approx([0, 0, -50], abs=0.1)
    assert np.abs(flange - flange[0])[:, :2].max() < 0.1
    assert back[-1] == pytest.approx(HOME)
    assert np.linalg.norm(np.diff(flange, axis=0), axis=1).max() / np.diff(t).min() <= 30.5


@pytest.mark.parametrize("line, reason", [
    ("j7 10", "sign"), ("j9 +10", "unknown command"), ("z +5000", "cannot go straight"), ("speed 80", "speed must be"), ("go nowhere", "no such pose"),
    ("joints 0 0 0", "seven angles"), ("j4 =400", "J4 may only"), ("j1 +0", "there already")])
def test_refused_commands(planner, line, reason):
    with pytest.raises(ValueError, match=reason):
        planner.plan([line], HOME)


def test_no_point_of_the_arm_is_faster_than_allowed(planner, model):
    for _, t, q in planner.plan((ROOT / "arm_move" / "air_wipe.txt").read_text().splitlines(), HOME):
        tcp, _, points = model.path(q)
        way = np.linalg.norm(np.diff(np.concatenate([tcp[:, None], points], axis=1), axis=0), axis=2).max(1)
        assert (1000 * way / np.diff(t)).max() <= MAX_SPEED + 0.01


def test_the_elbow_may_open_but_not_fold(planner):
    assert planner.shapes.gap(HOME)[0] > 0.1
    gap, pair = planner.shapes.gap(FOLDED)
    assert gap < 0.015 and pair == "link2 and link5"
    planner.plan(["j4 +20"], FOLDED)
    with pytest.raises(ValueError, match="link2 and link5 would come within"):
        planner.plan(["j4 -5"], FOLDED)


def test_the_room_is_a_limit(model):
    lines = ["joints 0 24.7 0 83.3 0 -31.4 -90"]
    kin = ArmKinematics(simlib.TOOL_XML)
    Planner(kin, model, {}, Shapes(model, "gripper", [0.9, 0.4, 0.35, 0.55, 0.95])).plan(lines, HOME)
    with pytest.raises(ValueError, match="ahead"):
        Planner(kin, model, {}, Shapes(model, "gripper", [0.7, 0.4, 0.35, 0.55, 0.95])).plan(lines, HOME)


def test_samples_keep_both_ends():
    q = np.linspace(0, 1, 501)[:, None] * np.ones(7)
    i = samples(q)
    assert i[0] == 0 and i[-1] == 500 and np.diff(q[i, 0]).max() < 0.023


def test_invisible_characters_of_the_terminal_are_dropped():
    assert _clean("\udcd0j5 +30\u200b") == "j5 +30"


def test_the_guard_is_silent_in_normal_motions_and_stops_the_folding_elbow(model, run):
    watch, reasons = Watch(Shapes(model, "gripper"), torques=True), []
    for t, q, effort in zip(*run, strict=True):
        if reason := watch.step(t, q, effort):
            reasons.append((t, np.degrees(q[3]), reason))
            break
    (t, elbow, reason), = reasons
    assert "link2 and link5" in reason and t > 60               # a minute of motions without a false alarm
    assert 15 < elbow < 25 and watch.shapes.gap(run[1][np.searchsorted(run[0], t)])[0] > 0.025
    assert STOP_GAP < PLAN_GAP


@pytest.mark.parametrize("force", [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
def test_the_guard_feels_a_push(model, run, force):
    t, q, effort = run
    m, d, start, jacobian = model.m, model.d, 47.0, np.zeros((3, model.m.nv))
    watch = Watch(Shapes(model, "gripper"), torques=True)
    for now, pose, torque in zip(t, q, effort, strict=True):
        push = np.clip(50 * (now - start), 0, 60)               # growing by 50 N/s on the tool
        model.fk(pose)
        flange = model.links[-1]
        mujoco.mj_comPos(m, d)
        mujoco.mj_jac(m, d, jacobian, None, d.xpos[flange] + 0.15 * d.xmat[flange].reshape(3, 3)[:, 2], flange)
        if reason := watch.step(now, pose, torque - (jacobian.T @ np.array(force, float) * push)[watch.shapes.dof]):
            assert "pushes" in reason and 5 < push < 30
            return
    pytest.fail("not noticed")


def test_the_page_moves_the_arm_only_for_its_own_user(planner):
    from arm_ui import Ui, server

    class Arm:
        def __init__(self):
            self.q, self._stopped = HOME.copy(), None

        def current_q(self):
            return self.q.copy()

        def stop(self, why):
            self._stopped = self._stopped or why

        def reset(self):
            self._stopped = None

        def run_path(self, t, q, what):
            for now, pose in zip(t, q, strict=True):
                if self._stopped:
                    raise RuntimeError(f"{what}: stopped ({self._stopped})")
                self.q = pose
                time.sleep(0.01)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    arm = Arm()
    httpd = server(Ui(arm, planner, lambda q: "", "/dev/null"), port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://localhost:{port}"
    token = urllib.request.urlopen(url).read().decode().split('token = "')[1].split('"')[0]

    def post(path, data=None, **headers):
        request = urllib.request.Request(url + path, json.dumps(data or {}).encode(), {"X-Token": token, **headers})
        try:
            return 200, json.loads(urllib.request.urlopen(request).read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    assert post("/stop", **{"X-Token": "wrong"})[0] == 403 and post("/stop", Host="evil.example")[0] == 403 and arm._stopped is None
    code, state = post("/plan", {"lines": ["j1 +20"], "speed": 50})
    assert code == 200 and (arm.q == HOME).all()                # planning moves nothing
    assert post("/move", {"plan": state["plan"] - 1})[0] == 400
    assert post("/move", {"plan": state["plan"]})[0] == 200
    time.sleep(0.1)
    assert post("/plan", {"lines": ["j1 -5"], "speed": 50})[0] == 400          # one motion at a time
    assert post("/stop")[1]["stopped"] == "STOP on the page"
    time.sleep(0.5)                                             # the error text waits for the driver's log
    _, state = post("/plan", {"lines": ["j1 -5"], "speed": 50})
    assert post("/move", {"plan": state["plan"]})[0] == 400     # not before the reset
    httpd.shutdown()


def test_the_start_script_ignores_a_cyrillic_letter_and_needs_the_camera(tmp_path):
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\n[ "$1" != run ] || printf "%s\\n" "$@"\n')
    docker.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path)}
    script = str(ROOT / "arm_move" / "move.sh")
    out = subprocess.run([script, "tool:=none", "stand:=0.3,0.3,1.0\u0454"], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert out.returncode == 0 and out.stdout.splitlines()[-1] == "stand:=0.3,0.3,1.0", out.stderr
    if not list(Path("/dev").glob("video*")):
        out = subprocess.run([script, "search", "arm:=real"], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        assert out.returncode == 1 and "No camera" in out.stderr

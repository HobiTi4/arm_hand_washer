"""docker/run.sh: which container it would start. `docker` is a stub that writes down its arguments, nothing is started."""
import glob
import os
import subprocess
from pathlib import Path

import pytest

RUN_SH = Path(__file__).parents[1] / "docker" / "run.sh"
ADDRESS = "192.0.2.7"                                           # reserved for documentation


@pytest.fixture
def run(tmp_path):
    """run(arguments..., environment...) -> (finished process, arguments of `docker run`)"""
    stub, calls = tmp_path / "bin" / "docker", tmp_path / "calls"
    stub.parent.mkdir()
    stub.write_text(f'#!/usr/bin/env bash\n[ "$1" = run ] && printf "%s\\n" "$@" > {calls}\nexit 0\n')
    stub.chmod(0o755)

    def run(*args, **env):
        base = {"PATH": f"{stub.parent}:{os.environ['PATH']}", "HOME": str(tmp_path)}
        p = subprocess.run([str(RUN_SH), *args], env={**base, **env}, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        return p, calls.read_text().splitlines() if calls.exists() else []
    return run


def test_a_simulated_run(run, tmp_path):
    p, args = run("scene:=board", DISPLAY=":0")
    assert p.returncode == 0, p.stderr
    assert "host" not in args and "ghcr.io/hobiti4/arm-ros:app" in args
    assert {"ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST", "ROS_LOG_DIR=/data/log", f"{tmp_path}/arm_wipe:/data"} <= set(args)
    assert args[-2:] == ["params_file:=/data/poc.yaml", "scene:=board"]
    config = tmp_path / "arm_wipe" / "poc.yaml"
    config.write_text("mine")
    run()
    assert config.read_text() == "mine", "the operator's parameters were overwritten"


def test_only_the_real_arm_gets_the_network_of_the_computer(run):
    p, args = run("arm:=real", f"robot_ip:={ADDRESS}", "window:=manual", DISPLAY=":0")
    assert args[args.index("--network") + 1] == "host" and "emergency stop" in p.stderr


@pytest.mark.skipif(bool(glob.glob("/dev/video*") + glob.glob("/dev/media*")), reason="this computer has a camera")
def test_the_real_camera_must_be_there(run):
    p, args = run("arm:=real", f"robot_ip:={ADDRESS}", "window:=camera", DISPLAY=":0")
    assert p.returncode == 1 and not args and "usbipd" in p.stderr


def test_no_rviz_without_a_display_and_other_commands(run):
    assert "rviz:=false" in run()[1]
    args = run("python3", "make_scene.py", "/data/scene")[1]
    assert args[-3:] == ["python3", "make_scene.py", "/data/scene"] and "wipe" not in args


def test_another_image(run):
    assert "arm-ros:mine" in run(ARM_ROS_IMAGE="arm-ros:mine")[1]

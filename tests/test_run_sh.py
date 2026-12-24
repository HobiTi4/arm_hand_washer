"""docker/run.sh: which container it would start. `docker` is a stub that writes down its arguments, nothing is started."""
import glob
import os
import pty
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

    def run(*args, terminal=False, **env):
        base = {"PATH": f"{stub.parent}:{os.environ['PATH']}", "HOME": str(tmp_path)}
        out = dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if terminal:
            _, tty = pty.openpty()
            out = dict(stdin=tty, stdout=tty, stderr=tty)
        p = subprocess.run([str(RUN_SH), *args], env={**base, **env}, text=True, **out)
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


def test_docker_stop_reaches_every_process(run):
    """In a terminal ros2 launch does not pass SIGINT on (test_wipe_launch_run.py): docker-init has to send it to all."""
    in_terminal, without = run(terminal=True)[1], run()[1]
    for args in (in_terminal, without):
        assert args[args.index("--stop-signal") + 1] == "SIGINT" and int(args[args.index("--stop-timeout") + 1]) >= 20
    assert "TINI_KILL_PROCESS_GROUP=1" in in_terminal and "-it" in in_terminal
    assert "TINI_KILL_PROCESS_GROUP=1" not in without           # there it would arrive twice and interrupt what nodes still write


def test_a_web_page_is_only_for_this_computer(run):
    _, args = run("bash", "-c", "true", ARM_WEB_PORT="8080", ARM_CAMERA="1")
    assert "127.0.0.1:8080:8080" in args and "127.0.0.1:8081:8081" in args
    _, args = run("bash", "-c", "true")
    assert not any(":808" in a for a in args)

"""System tests: run the simulation (MuJoCo) and, where needed, ROS nodes, and check the whole thing works.

MuJoCo-only tests run everywhere (also in the CI lint/test job, CPU only). Tests that need ROS take the `ros`
fixture: it skips them unless the workspace is built and sourced, i.e. in the arm-ros container:

    docker run --rm -v <repo>:/project -w /project ghcr.io/hobiti4/arm-ros:jazzy bash -c '
      source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash &&
      cd ros_ws && colcon build --symlink-install && source install/setup.bash &&
      cd /project && python3 -m pytest tests/system -v'

Pictures a test wants to keep go to ros_ws/log/system_tests/ (gitignored).
"""
import os
import secrets
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ros_ws" / "log" / "system_tests"


@pytest.fixture
def ros():
    """rclpy initialised in an isolated ROS domain; skips the test where the built workspace is not sourced."""
    pytest.importorskip("rclpy")
    pytest.importorskip("window_washer_msgs.msg")
    import rclpy
    # random, not from the PID: that is the same in every fresh container, and containers share the host network
    os.environ.setdefault("ROS_DOMAIN_ID", str(1 + secrets.randbelow(100)))
    rclpy.init()
    yield rclpy
    rclpy.try_shutdown()


@pytest.fixture
def out_dir():
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT

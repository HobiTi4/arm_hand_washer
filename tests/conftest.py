"""Shared test setup: the sim scripts (simlib, generate, ...), cv/ and the window_washer package import without ROS.

File paths live in simlib (SCENE_XML, TOOL_XML, CONFIG, WINDOW_SIM).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim" / "xarm7_window_head" / "scripts"), str(ROOT / "ros_ws" / "src" / "window_washer"), str(ROOT / "cv")]
sys.path[3:3] = [str(ROOT / "arm_move"), str(ROOT / "camera_test")]
sys.path.append(str(ROOT / "ros_ws" / "src" / "window_washer" / "test"))
from timing_repeat import pytest_configure, pytest_runtest_protocol  # noqa: E402, F401  (tests marked `timing`)

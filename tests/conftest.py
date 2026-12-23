"""Shared test setup: the sim scripts (simlib, generate, ...), cv/ and the window_washer package import without ROS.

File paths live in simlib (SCENE_XML, TOOL_XML, CONFIG, WINDOW_SIM).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim" / "xarm7_window_head" / "scripts"), str(ROOT / "ros_ws" / "src" / "window_washer"), str(ROOT / "cv")]

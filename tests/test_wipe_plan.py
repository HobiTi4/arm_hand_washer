"""The shared run parameters are safe by default and complete."""
from pathlib import Path

import yaml

POC = Path(__file__).resolve().parents[1] / "ros_ws" / "src" / "window_washer" / "config" / "poc.yaml"


def test_default_run_does_not_touch_the_surface():
    p = yaml.safe_load(POC.read_text())["/**"]["ros__parameters"]
    assert p["press_depth"] <= -0.02                       # dry run: well off the surface
    assert 0 < p["wipe_speed"] <= p["max_tcp_speed"] <= 0.05          # first runs on the arm: <= 50 mm/s (CLAUDE.md)
    assert 0 < p["transfer_speed_scale"] <= 0.1

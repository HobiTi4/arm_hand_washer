"""The complete run as an operator does it: wipe.launch.py on the simulated arm with contact forces, a small window and a small
board, first a dry run and then one with contact. full_run.py does it with surfaces of full size.

    FULL_SCENARIO=1 python3 -m pytest -s tests/system/test_full_run.py          # in tests/in_container.sh, 6-11 minutes
"""
import os

import numpy as np
import pytest
import yaml
from full_run import Session
from window_washer.run_log import states_at
from window_washer.safety import CLEARANCE
from window_washer.topics import DONE, LANE, PLANNING, TRANSFER, WAIT_CONFIRM

# GitHub's machines stand still for 0.3-0.4 s now and then, and the arm then stops, as it should: too shaky for CI
pytestmark = pytest.mark.skipif(not os.environ.get("FULL_SCENARIO"), reason="off in CI, run it with FULL_SCENARIO=1")
SMALL = dict(width=0.5, height=0.4, distance=0.8)
# only the ways between the lanes are faster than on the arm, to keep the test short; the lanes and their limits are not
FAST = dict(transfer_speed=0.12, max_arm_speed=0.3, max_tcp_speed=0.13)


def check(run, press_depth):
    n, data = run.numbers, run.data
    print(run)
    short = [s if s.startswith(LANE) else s.partition(":")[0] for s in run.states]
    states = [s for before, s in zip([""] + short, short, strict=False) if s != before]
    lanes = [f"{LANE}: {i}, lane {i + 1} of 2 from the left" for i in range(2)]
    assert states == [PLANNING, WAIT_CONFIRM, *(s for lane in lanes for s in (TRANSFER, lane)), TRANSFER, DONE]
    assert n["press_depth"] == press_depth and n["problems"] == []
    assert n["coverage"] >= n["planned_coverage"] - 0.02 and n["planned_coverage"] > 0.7
    assert n["max_tcp_speed"] < 1.1 * FAST["max_tcp_speed"] and n["max_tcp_speed_in_lanes"] < 1.1 * 0.04
    assert run.home_error < 0.011                                                       # goal tolerance of the controller
    force, state = np.nan_to_num(data["force_true"]), states_at(run.info["events"], data["t"])[0]
    assert np.isfinite(data["force_true"]).mean() > 0.95
    assert force[state != LANE].max() == 0 and run.transfer_gap > CLEARANCE
    if press_depth < 0:
        assert force.max() == 0 and run.transfer_gap > -press_depth - 0.01              # also between the lanes, as the plan says
    else:
        assert n["force"]["share_in_band"] >= 0.9 and 15 < force.max() < 35


@pytest.mark.parametrize("kind", ["window", "board"])
def test_dry_run_then_contact(ros, tmp_path, kind):
    (tmp_path / "poc.yaml").write_text(yaml.safe_dump({"/**": {"ros__parameters": FAST}}))
    session = Session(ros, tmp_path / kind, dict(kind=kind, **SMALL), params_file=tmp_path / "poc.yaml")
    try:
        session.wipe()                                      # as poc.yaml has it: 5 cm off the surface
        session.wipe(press_depth=0.005)
    finally:
        session.close()
    dry, contact = session.runs()
    check(dry, -0.05)
    check(contact, 0.005)
    assert "COLLISION" not in session.log                   # only the rubber ever touches, and only the surface
    assert session.left == []

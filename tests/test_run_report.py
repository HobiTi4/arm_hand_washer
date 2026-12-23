"""The numbers of the report, on motions whose result is known."""
import numpy as np
import pytest
import run_report
import simlib
from window_washer.run_log import window_to_dict
from window_washer.window import Window

W = Window.from_yaml(simlib.WINDOW_SIM)                        # 0.8 x 1.0 m
DT = 0.01


def make_run(lanes, press_depth=0.005, result="done"):
    """TCP down the lanes [(u, v_top, v_bottom, force(v) or None)] at 50 mm/s, 6 cm off the surface in between."""
    uvd, force = [], []

    def go(b, speed, f=None):
        a = np.array(uvd[-1] if uvd else b, float)
        n = max(1, round(np.linalg.norm(b - a) / speed / DT))
        for s in np.arange(1, n + 1) / n:
            uvd.append(a + s * (b - a))
            force.append(f(uvd[-1][1]) if f else 0.0)

    for u, top, bottom, f in lanes:
        for d in (0.06, -press_depth):
            go(np.array([u, top, d]), 0.2)
        go(np.array([u, bottom, -press_depth]), 0.05, f)
        go(np.array([u, bottom, 0.06]), 0.2)
    uvd, n = np.array(uvd), len(uvd)
    R = np.column_stack([-W.rotation[:, 0], W.rotation[:, 1], -W.rotation[:, 2]])
    data = dict(t=DT * np.arange(n), tcp_pos=W.position + uvd @ W.rotation.T, tcp_rot=np.broadcast_to(R, (n, 3, 3)),
                force_true=np.array(force), force_est=np.full(n, np.nan))
    info = dict(start="", result=result, reasons=["force 40 N"] if result != "done" else [], press_depth=press_depth,
                parameters={}, window=window_to_dict(W), events=[])
    return info, data


def test_coverage_force_and_lanes_of_a_wiping_run():
    # lane 1 with 20 N; lane 2 overlaps it by 5 cm, with 20 N in the upper half and 30 N in the lower half
    info, data = make_run([(-0.2, 0.4, -0.4, lambda v: 20.0), (0.0, 0.4, -0.4, lambda v: 20.0 if v > 0 else 30.0)])
    n, a = run_report.analyse(info, data)
    assert n["coverage"] == pytest.approx(0.45 * 0.8 / 0.8, abs=0.01)
    assert np.mean(a["area"] == run_report.IN_BAND) == pytest.approx((0.25 * 0.8 + 0.2 * 0.4) / 0.8, abs=0.01)
    f = n["force"]
    assert f["source"] == "simulated" and f["mean"] == pytest.approx(22.5, abs=0.2) and (f["min"], f["max"]) == (20, 30)
    assert f["share_in_band"] == pytest.approx(0.75, abs=0.01) and f["std"] == pytest.approx(4.33, abs=0.1)
    assert [round(x["u"], 3) for x in n["lanes"]] == [-0.2, 0.0] and n["lanes"][1]["mean_force"] == pytest.approx(25, abs=0.2)
    assert n["max_tcp_speed"] == pytest.approx(0.2, abs=0.01) and n["max_tcp_speed_in_lanes"] == pytest.approx(0.05, abs=0.002)
    assert n["duration"] == pytest.approx(data["t"][-1]) and n["problems"] == []


def test_the_map_is_not_mirrored():
    _, a = run_report.analyse(*make_run([(0.2, 0.4, 0.2, lambda v: 20.0)]))        # up and to the right, seen from the robot
    rows, cols = np.nonzero(a["area"] >= 0)
    assert rows.mean() / a["area"].shape[0] == pytest.approx(0.2, abs=0.01)         # row 0 is the top
    assert cols.mean() / a["area"].shape[1] == pytest.approx(0.75, abs=0.01)


def test_lost_contact_is_not_hidden():
    info, data = make_run([(0.0, 0.4, -0.4, lambda v: 20.0 if v > 0 else 0.0)])
    n, _ = run_report.analyse(info, data)
    assert n["coverage"] == pytest.approx(0.25 * 0.4 / 0.8, abs=0.01)
    assert n["force"]["min"] == 0 and n["force"]["mean"] == pytest.approx(10, abs=0.2)
    assert any("no contact in 50 %" in p for p in n["problems"])


def test_dry_run_counts_the_path_and_reports_a_touch():
    n, _ = run_report.analyse(*make_run([(0.0, 0.4, -0.4, None)], press_depth=-0.05))
    assert n["dry_run"] and n["force"] is None and n["problems"] == []
    assert n["coverage"] == pytest.approx(0.25, abs=0.01) and n["closest_blade_distance"] == pytest.approx(0.05)
    n, _ = run_report.analyse(*make_run([(0.0, 0.4, -0.4, lambda v: 12.0)], press_depth=-0.02))
    assert any("touched the surface" in p and "12 N" in p for p in n["problems"])


def test_noisy_estimate_only():
    info, data = make_run([(0.0, 0.4, -0.4, lambda v: 20.0)])
    data["force_est"] = data["force_true"] + np.random.default_rng(0).normal(0, 5, len(data["t"]))
    data["force_true"] = np.full(len(data["t"]), np.nan)
    n, _ = run_report.analyse(info, data)
    assert n["force"]["source"] == "estimated" and n["force"]["mean"] == pytest.approx(20, abs=0.5)
    assert n["coverage"] == pytest.approx(0.25, abs=0.01)


def test_without_force_data_the_report_says_so():
    info, data = make_run([(0.0, 0.4, -0.4, None)], result="stopped")
    data["force_true"] = np.full(len(data["t"]), np.nan)
    n, _ = run_report.analyse(info, data)
    assert n["force"] is None and n["coverage"] == pytest.approx(0.25, abs=0.01)
    assert n["problems"][0] == "stopped; force 40 N" and any("no force data" in p for p in n["problems"])

"""Which windows reach the planner (window_washer.window_filter): plausibility, agreement of noisy results, manual entry."""
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from simlib import WINDOW_SIM
from window_washer.window import Window
from window_washer.window_error import apply_error, axis_angle_matrix
from window_washer.window_filter import WindowFilter, WindowLimits, check_window, describe, window_from_measurements

POC_YAML = Path(__file__).resolve().parents[1] / "ros_ws/src/window_washer/config/poc.yaml"
LIMITS = WindowLimits()
TRUTH = Window.from_yaml(WINDOW_SIM)
NEIGHBOUR = apply_error(TRUTH, offset_x=0.5)                    # a second pane next to the first one


def turned(window, axis, deg):
    return replace(window, rotation=axis_angle_matrix(axis, np.radians(deg)) @ window.rotation)


def noisy(window, rng):
    """A result of perception: sigma 2 mm in distance, 6 mm along the surface, 0.5 deg per axis, 8 mm in size."""
    turn = rng.normal(0, np.radians(0.5), 3)
    return replace(window, position=window.position + window.rotation @ rng.normal(0, [0.006, 0.006, 0.002]),
                   rotation=window.rotation @ axis_angle_matrix(turn, np.linalg.norm(turn)),
                   width=window.width + rng.normal(0, 0.008), height=window.height + rng.normal(0, 0.008))


def outlier(rng):
    """A wrong but plausible window somewhere in front of the arm."""
    return replace(apply_error(TRUTH, rng.uniform(-0.2, 0.2), rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4),
                               rng.uniform(-15, 15), rng.uniform(0, 180)),
                   width=rng.uniform(0.4, 1.4), height=rng.uniform(0.5, 1.5))


def search(result, n, rate=5.0):
    """Feed result(k), k = 0..n-1, to a new filter (None: drop-out). Returns (k, window) of the decision or (n, None)."""
    f = WindowFilter(LIMITS)
    for k in range(n):
        w = result(k)
        if w is not None and check_window(w, LIMITS) is None:
            found = f.add(w, k / rate)
            if found is not None:
                return k, found, f.status
    return n, None, f.status


def assert_close(window, truth, distance=0.003, position=0.008, angle_deg=0.8, size=0.01):
    d = truth.rotation.T @ (window.position - truth.position)
    assert abs(d[2]) < distance and np.hypot(d[0], d[1]) < position
    assert np.degrees(np.arccos(np.clip((np.trace(window.rotation.T @ truth.rotation) - 1) / 2, -1, 1))) < angle_deg
    assert np.allclose(window.rotation.T @ window.rotation, np.eye(3), atol=1e-9)
    assert abs(window.width - truth.width) < size and abs(window.height - truth.height) < size
    assert (window.kind, window.frame_id) == (truth.kind, truth.frame_id)


# --- plausibility

def test_real_windows_are_plausible():
    assert check_window(TRUTH, LIMITS) is None
    assert check_window(replace(TRUTH, kind="board"), LIMITS) is None
    for args in (dict(offset_left=0.4), dict(yaw_deg=15, tilt_deg=-10), dict(center_height=-0.2)):
        assert check_window(window_from_measurements(**{**dict(kind="window", distance=0.7, width=0.6, height=0.9,
                                                               center_height=0.4), **args}), LIMITS) is None, args


@pytest.mark.parametrize("bad, reason", [
    (replace(TRUTH, kind="door"), "kind"),
    (replace(TRUTH, width=0.1), "width"),
    (replace(TRUTH, height=3.0), "height"),
    (replace(TRUTH, position=np.array([75.0, 0, 0.45])), "distance"),              # centimetres
    (replace(TRUTH, position=np.array([0.2, 0, 0.1])), "distance"),
    (replace(TRUTH, position=np.zeros(3)), "arm base"),
    (replace(TRUTH, position=TRUTH.position + [0, 0, 1.0]), "NOT from the floor"),   # the stand of the scene is 1 m high
    (turned(TRUTH, [0, 0, 1], 180), "arm base"),                                   # normal into the glass
    (turned(TRUTH, [0, 0, 1], 80), "arm base"),
    (turned(TRUTH, [1, 0, 0], 90), "vertical"),                                    # width and height swapped
    (turned(TRUTH, [0, 1, 0], 45), "vertical"),                                    # leaning
])
def test_implausible_windows_are_rejected_with_a_reason(bad, reason):
    assert reason in check_window(bad, LIMITS)


# --- agreement of many results

def test_average_of_noisy_results():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        k, found, _ = search(lambda k, rng=rng: noisy(TRUTH, rng), 60)
        assert found is not None and k >= LIMITS.results - 1
        assert_close(found, TRUTH)


def test_outliers_and_dropouts_do_not_change_the_window():
    """30 % of the results are wrong windows, 30 % of the pictures give no result: always found, always the right one."""
    for seed in range(20):
        rng = np.random.default_rng(seed)

        def result(k, rng=rng):
            if rng.random() < 0.3:
                return None
            return outlier(rng) if rng.random() < 0.3 else noisy(TRUTH, rng)
        _, found, status = search(result, 400)
        assert found is not None, status
        assert_close(found, TRUTH)


def test_too_few_agreeing_results_are_not_published():
    """17 of 30 agree and the others are all different (no second window): 18 are needed."""
    f = WindowFilter(LIMITS)
    scattered = [replace(TRUTH, width=0.35 + 0.1 * k) for k in range(4)] + [replace(TRUTH, height=0.35 + 0.1 * k) for k in range(6)]
    scattered += [apply_error(TRUTH, offset_x=0.1 * k) for k in (-3, -2, -1)]
    for k, w in enumerate(scattered + [TRUTH] * 17):
        assert f.add(w, k) is None
    assert f.status == "only 17 of the last 30 results agree"
    assert [f.add(TRUTH, 30 + k) is not None for k in range(3)] == [False, False, True]     # 18 of 31, 19 of 32, 20 of 33


def test_two_alternating_windows_are_never_published():
    rng = np.random.default_rng(0)
    for other in (NEIGHBOUR, replace(TRUTH, kind="board"), replace(TRUTH, width=0.9), apply_error(TRUTH, normal_offset=0.03),
                  turned(TRUTH, [0, 0, 1], 8)):
        _, found, status = search(lambda k, w=other: noisy(w if k % 2 else TRUTH, rng), 60)
        assert found is None
        assert "two groups" in status


def test_two_windows_in_random_order_are_not_published():
    """By chance one of two equally frequent windows leads 18 : 12 or more for a moment. That must not be enough: seeds 0..199 have
    many such moments."""
    f, lucky = WindowFilter(LIMITS), 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        f.results.clear()
        for k in range(LIMITS.results + 2):
            first = rng.random() < 0.5
            found = f.add(TRUTH if first else NEIGHBOUR, k)
            assert found is None, (seed, k, f.status)
            if k >= LIMITS.results - 1:
                n_first = sum(w is TRUTH for _, w in f.results)
                lucky += max(n_first, len(f.results) - n_first) >= LIMITS.agree_share * len(f.results)
    assert lucky > 10


def test_a_rare_second_window_does_not_block_the_right_one():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        _, found, status = search(lambda k, rng=rng: noisy(NEIGHBOUR if rng.random() < 0.15 else TRUTH, rng), 200)
        assert found is not None, status
        assert_close(found, TRUTH)


def test_slow_drift():
    """A drifting result is not published while it drifts, but is once it stands still."""
    rng = np.random.default_rng(0)

    def result(k, step=0.0004, stop=1000):
        return noisy(apply_error(TRUTH, normal_offset=step * min(k, stop)), rng)
    _, found, status = search(lambda k: result(k), 45)
    assert found is None and "drift" in status
    k, found, status = search(lambda k: result(k, stop=60), 200)
    assert found is not None and k > 60, status
    assert_close(found, apply_error(TRUTH, normal_offset=0.0004 * 60), distance=0.005)


def test_a_drift_smaller_than_the_noise_limit_is_noticed():
    """0.1 mm per result without noise: the scatter stays small, only the trend shows it."""
    _, found, status = search(lambda k: apply_error(TRUTH, normal_offset=0.0001 * k), 60)
    assert found is None and "drift (position)" in status


@pytest.mark.parametrize("share", [0.5, 0.3])
@pytest.mark.parametrize("apart", [0.006, 0.008, 0.010, 0.012, 0.015])
def test_two_planes_close_together(apart, share):
    """`share` of the results lie on a plane a few mm behind the real one (glass and the front of its frame): the published
    plane is the real one, or there is none."""
    behind = apply_error(TRUTH, normal_offset=-apart)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        _, found, status = search(lambda k, rng=rng: noisy(behind if rng.random() < share else TRUTH, rng), 60)
        if share == 0.5 and apart >= 0.008:
            assert found is None, (seed, status)
        elif found is not None:
            assert abs(found.position[0] - TRUTH.position[0]) < 0.004, (seed, status)


def test_old_results_do_not_count():
    f = WindowFilter(LIMITS)
    for k in range(LIMITS.results - 1):
        assert f.add(TRUTH, 0.1 * k) is None
    assert f.add(TRUTH, 0.1 * k + LIMITS.max_age + 1) is None
    assert f.status == f"1 of {LIMITS.results} results collected"


def test_unsafe_limits_are_refused():
    for bad in (dict(results=1), dict(agree_share=0.5), dict(agree_share=1.2)):
        with pytest.raises(ValueError):
            WindowLimits(**bad)


# --- manual entry

def test_measurements_of_the_simulated_window():
    w = window_from_measurements("window", 0.75, 0.8, 1.0, 0.45)
    assert np.allclose(w.position, TRUTH.position) and np.allclose(w.rotation, TRUTH.rotation, atol=1e-6)
    assert (w.width, w.height, w.kind, w.frame_id) == (0.8, 1.0, "window", "link_base")


def test_signs_of_the_measurements():
    bottom_right, bottom_left, top_left, top_right = window_from_measurements(
        "board", 0.8, 1.0, 0.6, -0.1, offset_left=0.2, yaw_deg=10).corners()
    assert np.allclose(bottom_right, [0.8 + 0.5 * np.sin(np.radians(10)), 0.2 - 0.5 * np.cos(np.radians(10)), -0.4])
    assert top_left[0] < 0.8 < top_right[0] and top_left[1] > top_right[1]            # yaw > 0: the left edge is closer
    _, bottom_left, top_left, _ = window_from_measurements("board", 0.8, 1.0, 0.6, -0.1, tilt_deg=5).corners()
    assert top_left[0] < 0.8 < bottom_left[0]                                          # tilt > 0: the top edge is closer


def test_description_names_the_corners():
    text = "\n".join(describe(window_from_measurements("board", 0.8, 1.0, 0.6, 0.1, offset_left=0.2)))
    assert "BOARD, 1.000 m wide, 0.600 m high" in text
    assert "top left corner:     0.800 m ahead, 0.700 m to the LEFT, 0.400 m ABOVE the base" in text
    assert "bottom right corner: 0.800 m ahead, 0.300 m to the RIGHT, 0.200 m BELOW the base" in text
    assert "left and right edge: equally far" in text
    text = "\n".join(describe(window_from_measurements("window", 0.8, 1.0, 0.6, 0.1, yaw_deg=5, tilt_deg=-5)))
    assert "the LEFT edge is 0.087 m closer to the robot than the right edge" in text
    assert "the BOTTOM edge is 0.052 m closer to the robot than the top edge" in text
    assert "NOT from the floor" in text


def test_the_closer_edge_does_not_depend_on_where_the_window_is():
    shifted = "\n".join(describe(window_from_measurements("window", 0.75, 0.8, 1.0, 0.45, offset_left=0.3, yaw_deg=5)))
    assert "the LEFT edge is 0.070 m closer to the robot than the right edge" in shifted       # as poc.yaml says for yaw > 0
    beside = turned(replace(TRUTH, position=np.array([0.0, 0.75, 0.45])), [0, 0, 1], 90)        # facing -y, along the arm
    assert check_window(beside, LIMITS) is None
    assert "left and right edge: equally far" in describe(beside)


def test_poc_yaml_has_every_parameter():
    """The nodes read their parameters by name: a typo in poc.yaml would silently leave a default."""
    params = yaml.safe_load(POC_YAML.read_text())["/**"]["ros__parameters"]
    names = {f.name for f in fields(WindowLimits)}
    in_file = {k.removeprefix("window_"): v for k, v in params.items() if k.startswith("window_")}
    assert set(in_file) == names
    assert {f.name: type(in_file[f.name]) for f in fields(WindowLimits)} == {f.name: f.type for f in fields(WindowLimits)}
    assert check_window(TRUTH, WindowLimits(**in_file)) is None
    manual = {k.removeprefix("manual_") for k in params if k.startswith("manual_")}
    assert manual == {"kind", "distance", "width", "height", "center_height", "offset_left", "yaw_deg", "tilt_deg"}

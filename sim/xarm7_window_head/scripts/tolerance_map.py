#!/usr/bin/env python3
"""How wrong may the measured surface be? Plan on a wrong window, wipe the true one, look at the force.

    python3 tolerance_map.py /tmp/tolerance        # ~450 runs in 2 processes of 250 MB: over an hour

Every case is a complete run without ROS: the true scene comes from make_scene, the measured window is the truth plus an
error (window_error.apply_error), plan_wipe plans on the measured window (collisions checked against the measured
surroundings and the stand with its margin, as MoveIt does), and arm_sim.ArmSim wipes every lane in the true scene.
Writes runs.csv (one line per case; a second start goes on where the first one stopped) and tolerance_map.png, and prints
the table for the operator.

The rule for the operator needs no stiffness (rule_press): press the blade on a scale until it shows 3 kg, D is how far it
gave way. The depth behind the real surface, press_depth + error, must stay within D. It is checked here for blades from
2000 to 8000 N/m: scale_deflection simulates the scale, rule_cases are the wipes that follow the rule.

Sign of the error along the normal: + = the real surface is closer to the robot than measured, the blade presses harder.
"""
import csv
import itertools
import math
import multiprocessing
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, astuple, dataclass, fields
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")          # the processes are the parallel part

import numpy as np  # noqa: E402
import simlib  # noqa: E402
import yaml  # noqa: E402
from make_scene import make_scene  # noqa: E402

ROS_PKG = simlib.SIM.parents[1] / "ros_ws" / "src" / "window_washer"
sys.path.insert(0, str(ROS_PKG))
from window_washer.arm_sim import ArmSim  # noqa: E402
from window_washer.kinematics import ArmKinematics  # noqa: E402
from window_washer.lane_planner import plan_wipe  # noqa: E402
from window_washer.scene_objects import STAND_MARGIN  # noqa: E402
from window_washer.strokes import BLADE_LENGTH, tcp_rotation  # noqa: E402
from window_washer.window import Window, quat_xyzw_from_matrix  # noqa: E402
from window_washer.window_error import apply_error  # noqa: E402

POC = yaml.safe_load((ROS_PKG / "config" / "poc.yaml").read_text())["/**"]["ros__parameters"]
MAX_FORCE = POC["max_contact_force"]     # [N]
BAND = (15.0, 25.0)                      # [N] wanted normal force
PROCESSES = 2
DISTANCE = 0.80                          # [m] from the arm axis to the surface: the place the planner's README recommends
DEPTHS = (1, 2, 3, 4, 5, 6)              # [mm] press_depth; 6 is max_press_depth of poc.yaml
OFFSETS = range(-6, 7)                   # [mm] error along the normal
TILTS = (-0.8, -0.4, -0.2, -0.1, 0.1, 0.2, 0.4, 0.8)        # [deg]
# errors along the surface [mm]: the lanes keep 20 mm from its edges, but above and below the tool has less room
SHIFTS = [("right", s) for s in (-25, -15, 15, 25)] + [("up", s) for s in (-8, -6, -4, -2, 2, 4, 6, 8)]
STIFFNESS = 4000                         # [N/m] of the blade: assumed in generate.py, never measured
RUBBER = ("glass", "tool_rubber")
SCALE_FORCE = 3 * 9.81                   # [N] on the scale: below MAX_FORCE, and what the blade gives way then is D
RESERVE = 1.0                            # [mm] for reading the ruler and the scale
RULE_STIFFNESS = range(2000, 8001, 1000)


@dataclass(frozen=True)
class Case:
    kind: str                            # "window" or "board"
    press: float                         # press_depth [mm]
    normal: float = 0.0                  # real surface closer to the robot than measured [mm]
    lean: float = 0.0                    # measured window turned about its horizontal axis [deg]: error at top and bottom
    turn: float = 0.0                    # ... about its vertical axis [deg]: error at the left and right edge
    right: float = 0.0                   # measured window shifted to the right [mm]
    up: float = 0.0                      # ... and up [mm]
    stiffness: float = STIFFNESS         # of the blade [N/m]


@dataclass(frozen=True)
class Result:
    """Forces [N] on the true surface. mean, low, touching: between press_start and press_end of all lanes."""
    mean: float
    low: float                           # smallest
    peak: float                          # largest, approach and retract included
    touching: float                      # share of the time with contact
    reached: float                       # share of the lanes' area where the blade edge gets to the surface
    shallowest: float                    # planned depth of the blade edge behind the true surface [mm], over both ends
    deepest: float
    hits: str                            # contacts of anything but the rubber on the surface


def cases():
    both, ends = ("window", "board"), (DEPTHS[0], DEPTHS[-1])
    yield from (Case("window", d, normal=e) for d, e in itertools.product(DEPTHS, OFFSETS))
    # only press + error counts (the runs above show it), so the smallest and the largest press depth cover the rest
    for kind, stiffness in (("board", STIFFNESS), ("window", 2000), ("window", 8000)):
        yield from (Case(kind, d, normal=e, stiffness=stiffness) for d, e in itertools.product(ends, OFFSETS))
    yield from (Case(k, d, **{axis: a}) for d, k, axis, a in itertools.product((5, 3, 1), both, ("lean", "turn"), TILTS))
    # with the largest error along the normal that the table allows
    yield from (Case(k, 5, normal=3, **{axis: s}) for k, (axis, s) in itertools.product(both, SHIFTS))
    rng = np.random.default_rng(1)       # everything wrong at once: does the rule of the table hold there, too?
    for i in range(48):
        normal, lean, turn = np.round(rng.uniform((-3, -0.3, -0.3), (3, 0.3, 0.3)), 2)
        yield Case(both[i % 2], DEPTHS[i // 2 % 6], float(normal), float(lean), float(turn))


def scale_deflection(stiffness):
    """D [mm]: how far the blade gives way when it is pressed straight onto a flat surface with SCALE_FORCE."""
    depth = np.arange(-2.0, 14.1, 0.5)
    with tempfile.TemporaryDirectory() as folder:
        paths = make_scene(folder, distance=DISTANCE)
        window, arm = Window.from_yaml(paths.window), ArmKinematics(simlib.TOOL_XML)
        q, ok = arm.ik(np.tile(simlib.WORK_Q, (len(depth), 1)), window.position - depth[:, None] / 1e3 * window.normal,
                       tcp_rotation(window), iters=200)
        assert ok.all()
        sim = ArmSim(paths.mjcf, q[0])
    sim.m.joint("blade_compliance").stiffness[:] = stiffness
    t = (depth - depth[0]) / 5                              # 5 mm/s
    motion = sim.start(t, q)
    while sim.surface_force() < SCALE_FORCE:
        assert not motion.result, f"{SCALE_FORCE:.0f} N not reached"
        sim.step()
    return float(np.interp(motion.t, t, depth))


def rule_press(deflection, error):
    """press_depth [mm] by the rule: press_depth + error <= D - RESERVE, at most the deepest of DEPTHS, in steps of 0.5 mm.
    None (do not touch) if it is not more than the error: the blade would lose the surface."""
    press = min(math.floor(2 * (deflection - error - RESERVE)) / 2, DEPTHS[-1])
    return press if press > error else None


def rule_cases(deflections):
    """{(stiffness, error): the runs that follow the rule} for D of every stiffness as read from a ruler (0.5 mm): the real
    surface closer or farther by the error, turned by it, and closer with the reserve already used up."""
    found = {}
    width = make_size("window")[0]
    for (stiffness, d), error in itertools.product(deflections.items(), range(6)):
        press = rule_press(round(2 * d) / 2, error)
        if press:
            turn = round(math.degrees(math.asin(error / 500 / width)), 3)
            found[stiffness, error] = [Case("window", press, stiffness=stiffness, **e) for e in (
                dict(normal=error), dict(normal=-error), dict(turn=turn), dict(normal=error + RESERVE))]
    return found


def measured_window(true, case):
    """What perception would report for the window `true`."""
    return apply_error(true, normal_offset=-case.normal / 1e3, offset_x=case.right / 1e3, offset_y=case.up / 1e3,
                       tilt_deg=math.hypot(case.lean, case.turn), tilt_axis_deg=math.degrees(math.atan2(case.turn, case.lean)))


def plane_error(case, width, height):
    """Largest distance [mm] between the measured and the true surface, anywhere on it (at one of its corners)."""
    return abs(case.normal) + 500 * (height * math.sin(math.radians(abs(case.lean)))
                                     + width * math.sin(math.radians(abs(case.turn))))


def move_window(m, d, true, measured):
    """Move the window of a scene (glass, frame, sill, wall) from its true place to where it was measured."""
    base, body = d.body("link_base"), m.body("window")
    Rb = base.xmat.reshape(3, 3)
    turn = measured.rotation @ true.rotation.T
    p = Rb.T @ (d.body("window").xpos - base.xpos)
    x, y, z, w = quat_xyzw_from_matrix(Rb @ turn @ Rb.T @ d.body("window").xmat.reshape(3, 3))
    body.pos[:] = Rb @ (measured.position + turn @ (p - true.position)) + base.xpos
    body.quat[:] = w, x, y, z


def run(case, **scene):
    """Result of one case. scene: arguments of make_scene (default: the generated scene of that kind, DISTANCE away)."""
    with tempfile.TemporaryDirectory() as folder:
        paths = make_scene(folder, case.kind, **{"distance": DISTANCE, **scene})
        true, arm = Window.from_yaml(paths.window), ArmKinematics(simlib.TOOL_XML)
        plan, hits = plan_measured(moveit_scene(paths.mjcf), true, measured_window(true, case), arm, case.press / 1e3)
        wiping_force, peak, depths = [], 0.0, []
        for lane in plan.lanes:
            force, highest, touched = wipe(paths.mjcf, lane, case.stiffness)
            hits |= touched
            wiping_force.append(force[lane.wiping])
            peak = max(peak, highest)
            depths.append(edge_depth(arm, lane.q[lane.wiping], true))
    f, depth = np.concatenate(wiping_force), np.concatenate(depths)
    numbers = (f.mean(), f.min(), peak, np.mean(f > 0), np.mean(depth > 0), depth.min() * 1e3, depth.max() * 1e3)
    return Result(*(round(float(x), 4) for x in numbers), " ".join(sorted("+".join(h) for h in hits)))


def moveit_scene(scene_xml):
    """A copy of the scene with the stand as MoveIt has it, larger by STAND_MARGIN; returns its path."""
    tree = ET.parse(scene_xml)
    stand = tree.find(".//geom[@name='stand']")
    for key, grow in (("size", (1, 1, 0.5)), ("pos", (0, 0, 0.5))):
        stand.set(key, " ".join(map(str, np.array(stand.get(key).split(), float) + STAND_MARGIN * np.array(grow))))
    path = os.path.join(os.path.dirname(scene_xml), "moveit_scene.xml")
    tree.write(path)
    return path


def plan_measured(scene_xml, true, measured, arm, press_depth):
    """The plan for the window `measured`, and what it touches in the true scene besides the blade on the surface (as
    sorted pairs of names), with the real shape of the arm links. scene_xml: from moveit_scene."""
    m, d = simlib.load_scene(scene_xml, self_collisions=True)
    at = m.body("window").pos.copy(), m.body("window").quat.copy()
    move_window(m, d, true, measured)
    plan = plan_wipe(measured, lambda q: simlib.contacts(m, d, q) <= {RUBBER}, arm, press_depth, POC["wipe_speed"],
                     np.array(POC["home_q"]), POC["approach_dist"])
    m.body("window").pos[:], m.body("window").quat[:] = at
    hits = set().union(*(simlib.contacts(m, d, q) for lane in plan.lanes for q in lane.q))
    # the blade is not pushed back here, so its channel may reach the surface; wipe() sees whether it really does
    return plan, hits - {RUBBER, ("glass", "tool_channel")}


def edge_depth(arm, q, window):
    """(n, 21): depth [m] behind the surface of 21 points along the edge of the undeformed blade at joint positions q."""
    p, R = arm.fk(q)
    s = np.linspace(-BLADE_LENGTH / 2, BLADE_LENGTH / 2, 21)
    return (window.position - p) @ window.normal[:, None] - s * (R[:, :, 0] @ window.normal[:, None])


def wipe(scene_xml, lane, stiffness=STIFFNESS):
    """Wipe one LanePath in the scene. Returns the normal force [N] at the samples of the lane (the mean since the previous
    sample: a light contact switches off for single steps), the largest force, and what the tool touched besides the
    blade on the surface, as sorted pairs of names."""
    sim = ArmSim(scene_xml, lane.q[0])
    for name in simlib.ARM_LINKS:                           # only rough shapes here; plan_measured checks the real ones
        sim.m.geom_contype[sim.m.geom_bodyid == sim.m.body(name).id] = 0
    sim.m.joint("blade_compliance").stiffness[:] = stiffness
    qd = np.gradient(lane.q, lane.t, axis=0)
    qd[[0, -1]] = 0.0
    motion = sim.start(lane.t, lane.q, qd)
    force, n, peak, hits = np.zeros(len(lane.t)), np.zeros(len(lane.t)), 0.0, set()
    while not motion.result:
        for _ in range(5):                                  # looking at the contacts every 5 ms is enough
            sim.step()
        i = min(lane.t.searchsorted(motion.t), len(force) - 1)
        f = sim.surface_force()
        force[i], n[i], peak = force[i] + f, n[i] + 1, max(peak, f)
        hits.update(tuple(sorted(h)) for h in sim.unexpected_contacts())
    if motion.result != "succeeded":
        hits.add(("arm", motion.result.replace(" ", "_")))
    return force / np.maximum(n, 1), peak, hits


# ---- all cases, table, picture

def sweep(path, wanted):
    """{Case: Result} of the wanted cases; those already in the file are not run again."""
    types = [str if f.type is str else float for f in (*fields(Case), *fields(Result))]
    n, done = len(fields(Case)), {}
    if path.exists():
        with path.open(newline="") as f:
            for row in list(csv.reader(f))[1:]:
                v = [t(x) for t, x in zip(types, row, strict=True)]
                done[Case(*v[:n])] = Result(*v[n:])
    wanted = list(dict.fromkeys(wanted))
    todo = [c for c in wanted if c not in done]
    with path.open("a", newline="") as f, multiprocessing.Pool(PROCESSES, maxtasksperchild=1) as pool:
        out = csv.writer(f)
        if not done:
            out.writerow([x.name for x in (*fields(Case), *fields(Result))])
        for case, result in pool.imap_unordered(_job, todo):
            done[case] = result
            out.writerow([*astuple(case), *astuple(result)])
            f.flush()
            print(f"{len(done)} {asdict(case)} -> {result}", flush=True)
    return {c: done[c] for c in wanted}


def _job(case):
    return case, run(case)


def by_true_depth(runs, stiffness=STIFFNESS):
    """{true depth of the blade behind the surface [mm]: worst Result} of the runs with only an error along the normal:
    the force depends on press + error, not on how the two add up."""
    worst = {}
    for c, r in runs.items():
        if c == Case(c.kind, c.press, normal=c.normal, stiffness=stiffness) and float(c.press).is_integer():
            o = worst.setdefault(round(c.press + c.normal), r)
            worst[round(c.press + c.normal)] = Result(*(f(getattr(o, n), getattr(r, n)) for n, f in dict(
                mean=max, low=min, peak=max, touching=min, reached=min, shallowest=min, deepest=max, hits=max).items()))
    return worst


def operator_table(runs, stiffness=STIFFNESS):
    """Rows (error, press, low, peak, allowed): for a surface that is measured wrong by at most `error` [mm] anywhere, the
    press depths [mm] that wipe everywhere and stay below MAX_FORCE. `press` is the one of them that comes closest to the
    middle of BAND and stays below MAX_FORCE even if the error is RESERVE larger; the force is then between low and peak [N].
    press is None if there is no such depth."""
    at, rows = by_true_depth(runs, stiffness), []
    for error in range(max(OFFSETS) + 1):
        ok = lambda r: r.reached == 1 and r.low > 0 and r.peak <= MAX_FORCE and not r.hits
        allowed = [d for d in DEPTHS if all(ok(at[x]) for x in range(d - error, d + error + 1))]
        spare = [d for d in allowed if d + error + RESERVE in at and at[d + error + RESERVE].peak <= MAX_FORCE]
        press = min(spare, key=lambda d: abs(at[d].mean - sum(BAND) / 2), default=None)
        rows.append((error, press, *((at[press - error].low, at[press + error].peak) if press else (None, None)), allowed))
    return rows


def depth_at(at, force, name):
    """The true depth [mm] at which the force `name` of by_true_depth reaches `force` [N]; inf if it never does."""
    x = [d for d in sorted(at) if d >= 0]
    return float(np.interp(force, [getattr(at[d], name) for d in x], x, right=math.inf))


def print_tables(runs):
    for stiffness in (2000, STIFFNESS, 8000):
        at = by_true_depth(runs, stiffness)
        limit_at = depth_at(at, MAX_FORCE, "peak")
        print(f"\nblade {stiffness} N/m; press_depth + error (+ = real surface closer than measured): {BAND[0]:.0f}-{BAND[1]:.0f} N from "
              f"{depth_at(at, BAND[0], 'low'):.1f} to {depth_at(at, BAND[1], 'peak'):.1f} mm, {MAX_FORCE:.0f} N at " + (f"{limit_at:.1f} mm" if limit_at < math.inf else f"more than {max(at)} mm"))
        print("| surface wrong by at most, mm | press_depth, mm | force, N | also allowed, mm |\n|---|---|---|---|")
        for error, press, low, peak, allowed in operator_table(runs, stiffness):
            print(f"| {error} | {press} | {low:.0f}-{peak:.0f} | {allowed[0]}-{allowed[-1]} |" if press else f"| {error} | none | | |")
    size = {k: make_size(k) for k in ("window", "board")}
    at, wrong = by_true_depth(runs), []
    same = [abs(r.mean - at[c.press + c.normal].mean) for c, r in runs.items()
            if c == Case(c.kind, c.press, normal=c.normal) and c.press + c.normal in at]
    print(f"\nruns with the same press + error differ by at most {max(same):.2f} N")
    for c, r in runs.items():                               # does one number, the error at the worst corner, say it all?
        e = plane_error(c, *size[c.kind])
        if c.stiffness == STIFFNESS and not (c.right or c.up) and c.press + e <= max(at) and c.press - e >= min(at):
            if r.peak > limit(at, c.press + e, "peak") + 1 or r.low < limit(at, c.press - e, "low") - 1:
                wrong.append((c, r))
    print(f"\n{len(wrong)} runs with more or less force than the error at the worst corner allows (+-1 N)", *wrong, sep="\n  ")
    print("\nshifted along the surface, and whatever else touched something:")
    for c, r in runs.items():
        if r.hits or c.right or c.up:
            print(f"  {c.kind}, press {c.press:g}, normal {c.normal:+g} mm, lean {c.lean:+g}, turn {c.turn:+g} deg, right {c.right:+g}, "
                  f"up {c.up:+g} mm: {r.hits or 'nothing touched'}")


def print_rule(runs, deflections):
    found = rule_cases(deflections)
    print("\npress_depth by the rule (force: as measured; with the error 1 mm larger)\n| blade, N/m | D, mm |",
          " | ".join(f"error {e} mm" for e in range(6)), "|\n|---|---|" + "---|" * 6)
    for stiffness, d in deflections.items():
        cells = []
        for error in range(6):
            r = [runs[c] for c in found.get((stiffness, error), ())]
            cells.append(f"{found[stiffness, error][0].press:g} ({min(x.low for x in r[:3]):.0f}-{max(x.peak for x in r[:3]):.0f}; "
                         f"{r[3].peak:.0f} N)" if r else "-")
        print(f"| {stiffness} | {d:.1f} |", " | ".join(cells), "|")
    all_runs = [runs[c] for group in found.values() for c in group]
    inside = [runs[c] for group in found.values() for c in group[:3]]
    print(f"{len(all_runs)} runs by the rule: at most {max(r.peak for r in all_runs):.1f} N, contact during at least "
          f"{100 * min(r.touching for r in inside):.0f} % of the time, hits {sorted({r.hits for r in all_runs} - {''}) or 'none'}")


def make_size(kind):
    """(width, height) [m] of the generated scene of that kind."""
    w = Window.from_yaml(simlib.CONFIG / ("board_sim.yaml" if kind == "board" else "window_sim.yaml"))
    return w.width, w.height


def limit(at, depth, name):
    """The force `name` of by_true_depth at any depth [mm]."""
    x = sorted(at)
    return float(np.interp(depth, x, [getattr(at[i], name) for i in x]))


def plot(out, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted, "font.size": 10,
                         "axes.edgecolor": "#c2c2c2", "axes.titlelocation": "left", "axes.titlesize": 11})
    states = [("no contact", "#efefef", ink), (f"touches, below {BAND[0]:.0f} N", "#b6d5f8", ink),
              (f"always {BAND[0]:.0f}-{BAND[1]:.0f} N", "#0aac23", "#ffffff"), (f"up to {MAX_FORCE:.0f} N", "#fbb315", "#0b0b0b"),
              (f"above {MAX_FORCE:.0f} N: not safe", "#dc3c3d", "#ffffff")]
    state = lambda r: 4 if r.peak > MAX_FORCE or r.hits else 0 if r.peak == 0 else 3 if r.peak > BAND[1] else 1 if r.low < BAND[0] else 2
    fig = plt.figure(figsize=(16, 9.6))
    top = fig.add_gridspec(1, 3, left=0.045, right=0.985, top=0.865, bottom=0.535, wspace=0.12)
    low = fig.add_gridspec(1, 2, left=0.045, right=0.985, top=0.425, bottom=0.065, wspace=0.12)
    fig.text(0.045, 0.965, "How wrong may the measured surface be?", fontsize=17, weight="bold", va="center")
    fig.text(0.045, 0.93, "Largest contact force [N] in simulated wipes: planned on the measured window, wiped on the true one", color=muted, va="center")
    fig.legend(handles=[Patch(color=c, label=n) for n, c, _ in states], ncols=5, loc="upper right", bbox_to_anchor=(0.987, 0.985), frameon=False)
    for i, stiffness in enumerate((2000, STIFFNESS, 8000)):
        ax, at = fig.add_subplot(top[i]), by_true_depth(runs, stiffness)
        for d, e in itertools.product(DEPTHS, OFFSETS):
            r = at[d + e]
            _, color, text = states[state(r)]
            ax.add_patch(plt.Rectangle((e - 0.47, d - 0.46), 0.94, 0.92, color=color, lw=0))
            ax.text(e, d, f"{r.peak:.0f}", ha="center", va="center", color=text, fontsize=9.5)
        ax.set(xlim=(-6.6, 6.6), ylim=(0.4, 6.6), xticks=OFFSETS, yticks=DEPTHS, xticklabels=[f"{e:+d}" if e else "0" for e in OFFSETS],
               xlabel="real surface farther (-) or closer (+) than measured [mm]",
               title=f"Blade {stiffness} N/m" + (" (assumed so far)" if stiffness == STIFFNESS else f" ({stiffness / STIFFNESS:g} x the assumed)"))
        ax.set_ylabel("press_depth [mm]" if i == 0 else "")
        ax.tick_params(length=0), ax.spines[:].set_visible(False)

    a, b = fig.add_subplot(low[0]), fig.add_subplot(low[1])
    for ax in (a, b):
        ax.axhspan(*BAND, color="#0aac23", alpha=0.12, lw=0)
        ax.axhline(MAX_FORCE, color="#dc3c3d", lw=1.2, ls="--")
        ax.grid(color=grid, lw=0.8), ax.set_axisbelow(True), ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("contact force [N]"), ax.set_ylim(-1, 62)
    series = (("window", "lean", "window 0.8 x 1.0 m, leaning", "#257de0"), ("window", "turn", "window 0.8 x 1.0 m, turned", "#f47230"),
              ("board", "turn", "board 1.2 x 0.9 m, turned", "#00b894"))
    for i, (kind, axis, name, color) in enumerate(series):
        for x, t in enumerate(TILTS):
            r = runs[Case(kind, 5, **{axis: t})]
            a.plot([x + 0.2 * (i - 1)] * 2, [r.low, r.peak], color=color, lw=6, solid_capstyle="butt", label=name if x == 0 else None)
    a.set(xticks=range(len(TILTS)), xticklabels=[f"{t:+g}" for t in TILTS], xlabel="angle error of the measured surface [deg]",
          title="Angle error alone, press_depth 5 mm: smallest to largest force during the wipe")
    a.legend(frameon=False, loc="upper center", ncols=3, fontsize=9, handlelength=1)

    at = by_true_depth(runs)
    x = [d for d in sorted(at) if -2 <= d <= 12]
    for name, color, sign, label in (("peak", "#f47230", 1, "largest force, at press_depth + error"), ("low", "#257de0", -1, "smallest force, at press_depth - error")):
        points = [(c.press + sign * plane_error(c, *make_size(c.kind)), getattr(r, name)) for c, r in runs.items()
                  if c.stiffness == STIFFNESS and (c.lean or c.turn)]
        b.plot(*np.transpose(points), "o", ms=5, color=color, mec="#ffffff", mew=0.6, label=label)
        b.plot(x, [getattr(at[d], name) for d in x], color=color, lw=2)
    b.plot([], [], color=muted, lw=2, label="lines: error along the normal only")
    b.set(xlim=(-4, 14), xlabel="press_depth +- error of the surface at its worst corner [mm]",
          title="Runs with angle errors: the error at the worst corner limits the force")
    b.legend(frameon=False, loc="upper left", fontsize=9)
    for y, text in ((MAX_FORCE + 0.6, f"limit {MAX_FORCE:.0f} N"), (BAND[0] + 0.6, f"wanted {BAND[0]:.0f}-{BAND[1]:.0f} N")):
        b.text(13.9, y, text, color=muted, ha="right", fontsize=9)
    fig.savefig(out, dpi=110, facecolor="#ffffff")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: tolerance_map.py OUT_DIR")
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    deflections = {k: scale_deflection(k) for k in RULE_STIFFNESS}
    runs = sweep(out / "runs.csv", [*cases(), *itertools.chain(*rule_cases(deflections).values())])
    print_tables(runs)
    print_rule(runs, deflections)
    plot(out / "tolerance_map.png", runs)


if __name__ == "__main__":
    main()

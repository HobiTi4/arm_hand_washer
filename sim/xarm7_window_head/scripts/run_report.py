#!/usr/bin/env python3
"""What happened in a wiping run: python run_report.py <run folder>   (written by run_recorder, format in run_log.py)

Writes into the folder: report.png (one page), report.json (the numbers), run.gif (the arm replayed in MuJoCo).
People decide on the next run by this page, so it must never look better than what happened: whatever is not known or not
as planned is said in the red lines at the top (find_problems).

How it is counted
  lane      the state is LANE and the blade slides down the surface, so a lane that is only commanded does not count.
  contact   force above a threshold: the simulated force if recorded, else the estimate (averaged over EST_WINDOW, it is
            noisy; the threshold is above its error from joint friction), else unknown: then the lanes are taken as wiped.
            Never judged by the distance to /window: that may be the thing that is wrong.
  wiped     area swept by the whole width of the blade during contact in the state LANE; in a dry run (press_depth < 0)
            the area the blade passed in the lanes.
  force     statistics over the lanes, so a blade that loses the surface in a lane counts as 0 N and is not left out.
The map and the curves begin with the first motion after the plan was confirmed; the problems cover the whole record.
"""
import json
import math
import os
from pathlib import Path
import re
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ros_ws" / "src" / "window_washer"))
from window_washer.contact_force import ArmModel  # noqa: E402
from window_washer.run_log import END_STATES, load_run, states_at, window_from_dict  # noqa: E402
from window_washer.strokes import BLADE_LENGTH  # noqa: E402
from window_washer.topics import DONE, LANE, PLANNING, STOP_TOPIC, STOPPED, TRANSFER, WAIT_CONFIRM, parse_state  # noqa: E402

TOOL_XML = ROOT / "sim" / "xarm7_window_head" / "mjcf" / "xarm7_tool.xml"
BAND = (15.0, 25.0)            # [N] the wanted force
CONTACT_TRUE, CONTACT_EST = 1.0, 12.0      # [N] contact threshold; joint friction alone gives an estimate of up to ~11 N
EST_WINDOW = 0.25              # [s]
SLIDE_SPEED = 0.01             # [m/s] slower is pressing on or lifting off, not wiping
EDGE = 0.1                     # [s]
MAX_GAP = 0.2                  # [s] between two joint states; over a longer gap nothing is known
DEPTH_TOL = 0.002              # [m] off the planned depth in a lane
ONE_END = 0.04                 # [m] centre of force this far from the middle of the blade: it presses with one end
STILL = 0.02                   # [rad/s] a joint faster than this moves
FRAME = 0.05                   # [m] the frame around the surface, for the closest distance
PIXELS = 1000                  # map pixels per metre

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
LOW, IN_BAND, HIGH = range(3)                                          # force below, in, above BAND
COLORS = ("#00b894", "#257de0", "#f47230")                             # of these; COLORS[LOW] also without force data
EST_COLOR, BAD_COLOR = "#6a4ce2", "#dc3c3d"


def smooth(t, x, window):
    """Moving average over `window` seconds that ignores NaN."""
    n = max(1, round(window / np.median(np.diff(t))))
    ok, kernel = np.isfinite(x), np.ones(n)
    count = np.convolve(ok, kernel, "same")
    total = np.convolve(np.where(ok, x, 0.0), kernel, "same")
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def velocity(t, x, half=0.05):
    """d x / dt from the difference over 2 * half seconds: the noise of single joint readings does not matter."""
    a, b = np.maximum(t - half, t[0]), np.minimum(t + half, t[-1])
    at = lambda s: np.stack([np.interp(s, t, c) for c in x.T], axis=1)
    return (at(b) - at(a)) / (b - a)[:, None]


def swept(window, t, ends, mask):
    """Boolean map (row 0 = top, column 0 = left as seen from the robot) of the area the blade sweeps while mask holds.
    ends: (n, 2, 3) both blade ends in window coordinates."""
    w, h = round(window.width * PIXELS), round(window.height * PIXELS)
    img = Image.new("1", (w, h))
    draw = ImageDraw.Draw(img)
    px = np.stack([ends[..., 0] * PIXELS + w / 2, h / 2 - ends[..., 1] * PIXELS], axis=-1) - 0.5
    for i in np.flatnonzero(mask[:-1] & mask[1:] & (np.diff(t) <= MAX_GAP)):
        draw.polygon([*map(tuple, (px[i, 0], px[i, 1], px[i + 1, 1], px[i + 1, 0]))], fill=1)
    return np.array(img)


def best_force(true, est):
    """(source, force, contact threshold): the simulated force if it was recorded, else the estimate, else nothing."""
    if np.isfinite(true).any():
        return "simulated", true, CONTACT_TRUE
    if np.isfinite(est).any():
        return "estimated", est, CONTACT_EST
    return None, np.full(len(true), np.nan), np.nan


def centre_of_force(data, samples):
    """Where along the blade it presses [m from the middle], from the joint torques: the median over the samples."""
    arm = ArmModel(str(TOOL_XML))
    w = np.array([arm.wrench(data["q"][i], data["tau"][i], data["qd"][i]) for i in samples])
    return float(np.median(-w[:, 4] / w[:, 2]))


def find_problems(info, n, a):
    """What a person has to know first, as short sentences. Comparisons with nan (unknown) are false."""
    source, dry, lanes, inside, contact = a["source"], n["dry_run"], n["lanes"], a["inside"], a["contact"]
    unknown = lambda x: np.nan if x is None else x
    number = lambda x: 0.0 if not len(x) else float(np.nanmax(x))
    max_force, max_speed = (info["parameters"].get(k) for k in ("max_contact_force", "max_tcp_speed"))
    planned, share = unknown(n["planned_coverage"]), n["force"]["share_in_band"] if n["force"] else np.nan
    lost = np.mean(~contact[inside]) if inside.any() and source and not dry else 0.0
    in_lane, over = a["lane"] >= 0, np.isin(a["state"], END_STATES)
    # between the lanes the estimate is too rough to call it contact; a run that ends in a lane ends on the surface
    touch = contact & (in_lane | (source == "simulated")) & (dry | ~(in_lane | over))
    stands = np.isin(a["state"], (PLANNING, WAIT_CONFIRM)) & (a["since"] > 0.5)
    gap = float(np.diff(a["t"]).max())
    checks = [
        (info["result"] != DONE or info["reasons"], "; ".join([info["result"], *info["reasons"]])),
        (touch.any(), f"{'THE BLADE TOUCHED THE SURFACE IN A DRY RUN' if dry else 'the blade touched the surface between the lanes'}: "
                      f"{source} force up to {number(a['force'][touch]):.0f} N"),
        (unknown(n["peak_force"]) > unknown(max_force), f"{source} force up to {unknown(n['peak_force']):.0f} N, the limit is "
                                                        f"{unknown(max_force):.0f} N"),
        (n["max_tcp_speed"] > 1.05 * unknown(max_speed), f"TCP speed up to {1000 * n['max_tcp_speed']:.0f} mm/s, the limit is "
                                                         f"{1000 * unknown(max_speed):.0f} mm/s"),
        (None in (max_force, max_speed), "limits not known: the recorder ran without the parameter file"),
        (number(a["joint_speed"][stands]) > STILL, f"the arm moved while it had to wait, up to {number(a['joint_speed'][stands]):.2f} rad/s"),
        (source is None, "no force data: " + ("a touch would not be seen" if dry else "contact is assumed in the lanes, not measured")),
        (lost > 0.01, f"{'no contact' if source == 'simulated' else f'estimated force below {CONTACT_EST:.0f} N'} in "
                      f"{100 * lost:.0f} % of the lane time"),
        (share < 0.9, f"only {100 * share:.0f} % of the lane time with {BAND[0]:.0f}-{BAND[1]:.0f} N"),
        (abs(unknown(n["centre_of_force"])) > ONE_END, f"the blade presses with one end ({1000 * abs(unknown(n['centre_of_force'])):.0f} mm "
                                                       "from the middle), the map counts its whole width"),
        (n["max_depth_error"] > DEPTH_TOL, f"TCP up to {1000 * n['max_depth_error']:.0f} mm off the planned depth in the lanes"),
        (not lanes, "no lane was wiped"),
        (n["coverage"] < planned - 0.05, f"only {100 * n['coverage']:.0f} % covered, the plan was {100 * planned:.0f} %"),
        (any(text.startswith("/window:") for _, text in info["events"]), "another /window was published during the run"),
        (gap > MAX_GAP, f"no joint states for {gap:.1f} s"),
        (info["plan"]["press_depth"] is None, "press_depth of the plan is not in the record, taken from the motion"),
    ]
    return [text for bad, text in checks if bad]


def analyse(info, data):
    """(numbers for report.json, arrays for the pictures). The arrays cover the whole record, `begin` is where to show it from."""
    t, states = data["t"], [(when, parse_state(text)[0]) for when, text in info["events"]]
    confirmed = max((when for when, state in states if state == WAIT_CONFIRM), default=-np.inf)
    begin = min((when for when, state in states if state in (TRANSFER, LANE) and when >= confirmed), default=np.inf)
    if np.sum(t >= begin) < 10 or info["window"] is None:
        raise SystemExit(f"run_report: no motion in front of a window in this run: {'; '.join([info['result'], *info['reasons']])}")
    window, (state, since, _) = window_from_dict(info["window"]), states_at(info["events"], t)
    rel = (data["tcp_pos"] - window.position) @ window.rotation            # u, v, distance to the surface
    half_blade = BLADE_LENGTH / 2 * data["tcp_rot"][:, :, 0] @ window.rotation
    ends = np.stack([rel - half_blade, rel + half_blade], axis=1)
    v = velocity(t, rel)
    speed = np.linalg.norm(v, axis=1)
    in_state = data["lane"] >= 0
    lane = in_state & (v[:, 1] < -SLIDE_SPEED)
    press_depth = info["plan"]["press_depth"]
    if press_depth is None:
        press_depth = -float(np.median(rel[lane, 2])) if lane.any() else 0.0
    dry = press_depth < 0

    est = smooth(t, data["force_est"], EST_WINDOW)
    source, force, threshold = best_force(data["force_true"], est)
    contact = np.nan_to_num(force) > threshold
    # "LANE: 0, lane 2 of 8 from the left": people read the same number here as in the plan; without the text the index + 1
    names = {int(m[1]): m for _, text in info["events"] if (m := re.match(LANE + r": (\d+), lane (\d+) of (\d+)", text))}
    lanes = []
    for k in np.unique(data["lane"][lane]):
        i = np.flatnonzero(lane & (data["lane"] == k))
        f = force[i][np.isfinite(force[i])]
        name = names.get(int(k))
        lanes.append(dict(index=int(k), number=int(name[2]) if name else int(k) + 1, total=int(name[3]) if name else None, u=float(np.median(rel[i, 0])), v_top=float(rel[i[0], 1]), v_bottom=float(rel[i[-1], 1]),
                          t_start=float(t[i[0]]), t_end=float(t[i[-1]]), mean_force=float(f.mean()) if len(f) else None))
    wiped = contact & in_state if source and not dry else lane
    # LOW, IN_BAND or HIGH; in a dry run any contact is too much
    level = np.where(contact, HIGH, LOW) if dry else np.digitize(np.nan_to_num(force), BAND)
    # -1 = not wiped; where lanes overlap, the pass with the right force counts (dry run: the one that touched)
    area = np.full(swept(window, t, ends, wiped).shape, -1)
    for k in (LOW, HIGH, IN_BAND):
        area[swept(window, t, ends, wiped & (level == k))] = k
    # the statistics over the lanes leave out the EDGE seconds in which the blade is pressed on and lifted off
    inside = lane & (np.interp(t - EDGE, t, lane) == 1) & (np.interp(t + EDGE, t, lane) == 1)
    f = force[inside & np.isfinite(force)]
    stats = None
    if len(f) and not dry:
        stats = dict(source=source, mean=float(f.mean()), min=float(f.min()), max=float(f.max()), std=float(f.std()),
                     share_in_band=float((level[inside & np.isfinite(force)] == IN_BAND).mean()))
    pressing = np.flatnonzero(inside & contact & np.isfinite(data["tau"]).all(axis=1) & np.isfinite(data["qd"]).all(axis=1))[::10]
    above = np.all(np.abs(ends[..., :2]) < [window.width / 2 + FRAME, window.height / 2 + FRAME], axis=2)

    numbers = dict(start=info["start"], result=info["result"], reasons=info["reasons"], dry_run=dry,
                   press_depth=press_depth, duration=float(t[-1] - begin), coverage=float((area >= 0).mean()),
                   planned_coverage=info["plan"]["coverage"], plan_notes=info["plan"]["notes"],
                   force=stats, force_source=source, peak_force=float(np.nanmax(force)) if source else None,
                   centre_of_force=centre_of_force(data, pressing) if source == "simulated" and len(pressing) else None,
                   max_depth_error=float(np.abs(rel[inside, 2] + press_depth).max()) if inside.any() else 0.0,
                   closest_blade_distance=float(ends[..., 2][above].min()) if above.any() else None,       # not beside the window
                   max_tcp_speed=float(speed.max()), max_tcp_speed_in_lanes=float(speed[inside].max()) if inside.any() else None,
                   lanes=lanes)
    arrays = dict(window=window, begin=begin, t=t, q=data["q"], state=state, since=since, lane=data["lane"], rel=rel, speed=speed,
                  joint_speed=np.abs(velocity(t, data["q"])).max(axis=1), est=est, force=force, source=source, wiped=wiped, level=level,
                  area=area, contact=contact, inside=inside)
    numbers["problems"] = find_problems(info, numbers, arrays)
    numbers["cautions"] = [] if source != "estimated" else [
        "contact and force are only estimated from the joint torques (error ~10 N, sometimes more): check the surface by eye"]
    return numbers, arrays


def draw_map(ax, n, a):
    w, h = a["window"].width, a["window"].height
    tint = lambda color: 0.45 * np.array(matplotlib.colors.to_rgb(color)) + 0.55
    rgb = np.array([tint(c) for c in COLORS] + [(0.94,) * 3])[a["area"]]       # -1 (not wiped) is the last colour
    ax.imshow(rgb, extent=(-w / 2, w / 2, -h / 2, h / 2), interpolation="nearest")
    for lane in n["lanes"]:
        ax.annotate("", (lane["u"], lane["v_bottom"]), (lane["u"], lane["v_top"]), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
        ax.text(lane["u"], h / 2 + 0.012, str(lane["number"]), ha="center", va="bottom", fontsize=12, color=INK)
    if n["dry_run"]:
        labels = ["passed by the blade", None, "touched the surface" if (a["area"] == HIGH).any() else None, "not passed"]
    elif n["force_source"]:
        labels = [f"below {BAND[0]:.0f} N", f"{BAND[0]:.0f}-{BAND[1]:.0f} N", f"above {BAND[1]:.0f} N", "not wiped"]
    else:
        labels = ["passed by the blade, force unknown", None, None, "not passed"]
    ax.legend(handles=[matplotlib.patches.Patch(color=c, label=s) for c, s in zip([*map(tint, COLORS), "0.94"], labels, strict=True) if s],
              loc="upper center", bbox_to_anchor=(0.5, 0), borderaxespad=4.2, ncols=4, frameon=False, fontsize=10, handlelength=1.2, columnspacing=1.2)
    ax.set_title(f"{'Board' if a['window'].kind == 'board' else 'Window'} {w:.2f} x {h:.2f} m, seen from the robot", pad=24, fontsize=12, color=INK)
    ax.set_xlabel(f"m from the centre; the whole {100 * BLADE_LENGTH:.0f} cm blade is counted", color=MUTED)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_color(MUTED)


def draw_times(axes, info, n, a):
    t, limits = a["t"], info["parameters"]
    ax_f, ax_v, ax_d = axes
    stops = [when for when, text in info["events"] if text.startswith((STOPPED, STOP_TOPIC))]
    for ax in axes:
        for lane in n["lanes"]:
            ax.axvspan(lane["t_start"], lane["t_end"], color="0.96", lw=0)
        if stops:
            ax.axvline(stops[0], color=BAD_COLOR, lw=1.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_xlim(a["begin"], t[-1])

    def reference(ax, y, text):
        ax.axhline(y, color=MUTED, lw=1.2, dashes=(6, 4))
        ax.annotate(text, (1, y), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points", va="center", fontsize=10, color=MUTED)

    title = lambda ax, s: ax.set_title(s, loc="left", fontsize=12, color=INK)
    ax_f.axhspan(*BAND, color=COLORS[IN_BAND], alpha=0.15, lw=0)
    ax_f.annotate(f"{BAND[0]:.0f}-{BAND[1]:.0f} N", (1, np.mean(BAND)), xycoords=("axes fraction", "data"), xytext=(4, 0),
                  textcoords="offset points", va="center", fontsize=10, color=MUTED)
    est_label = "estimate from joint torques"
    if a["source"] == "simulated" and np.isfinite(a["est"]).any():
        ax_f.plot(t, a["est"], color=EST_COLOR, lw=1.0, label=est_label)
    if a["source"]:
        ax_f.plot(t, a["force"], color=INK, lw=1.4,
                  label="simulated (true)" if a["source"] == "simulated" else est_label)
        ax_f.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2, frameon=False, fontsize=10)
    else:
        ax_f.text(0.5, 0.5, "no force data", transform=ax_f.transAxes, ha="center", va="center", fontsize=14, color=MUTED)
    ax_f.set_ylim(-2, max(40.0, 1.1 * (n["peak_force"] or 0)))
    if "max_contact_force" in limits:
        reference(ax_f, limits["max_contact_force"], "limit")
    for lane in n["lanes"]:
        ax_f.text((lane["t_start"] + lane["t_end"]) / 2, 5, str(lane["number"]), ha="center", va="center", fontsize=12, color=INK,
                  bbox=dict(facecolor="0.96", edgecolor="none", pad=1.5))
    title(ax_f, "Force on the surface, N")

    ax_v.plot(t, 1000 * a["speed"], color=INK, lw=1.4)
    if "max_tcp_speed" in limits:
        reference(ax_v, 1000 * limits["max_tcp_speed"], "limit")
    ax_v.set_ylim(0, 1100 * max(limits.get("max_tcp_speed", 0), a["speed"][t >= a["begin"]].max()))
    title(ax_v, "TCP speed, mm/s")

    target = -1000 * n["press_depth"]
    ax_d.plot(t, 1000 * a["rel"][:, 2], color=INK, lw=1.4)
    ax_d.axhline(0, color=MUTED, lw=1.2)
    reference(ax_d, target, f"planned {target:.0f}")
    ax_d.set_ylim(min(-10, target - 10), max(40, 2 * target))
    title(ax_d, "TCP distance to /window, mm, from the joint angles (below 0: pressed in)")
    ax_d.set_xlabel("s", color=MUTED)


def draw_page(path, info, n, a):
    lines = [(f"! {'   ! '.join(n['problems'])}", BAD_COLOR)] if n["problems"] else [("no problems found", MUTED)]
    lines += [(f"Note: {c}", INK) for c in n["cautions"]] + ([(f"Plan: {n['plan_notes']}", MUTED)] if n["plan_notes"] else [])
    lines = [(part, color) for text, color in lines for part in textwrap.wrap(text, 165)]
    extra = 0.22 * max(0, len(lines) - 2)                      # [inch] more room for more lines
    height = 9.4 + extra
    top = lambda inch: 1 - inch / height
    fig = plt.figure(figsize=(15, height), facecolor="white")
    grid = fig.add_gridspec(3, 2, width_ratios=(1, 1.45), left=0.05, right=0.925, top=top(2.5 + extra), bottom=1.08 / height,
                            wspace=0.13, hspace=0.42)
    kind = f"Dry run, planned {-1000 * n['press_depth']:.0f} mm off the surface" if n["dry_run"] else f"Wiping run, {1000 * n['press_depth']:.0f} mm press depth"
    fig.text(0.05, top(0.52), f"{kind}: {n['result']}", fontsize=20, weight="bold", color=INK)
    fig.text(0.925, top(0.52), info["start"], fontsize=12, color=MUTED, ha="right")
    for i, (text, color) in enumerate(lines):
        fig.text(0.05, top(0.84 + 0.22 * i), text, fontsize=12, color=color)
    guess = ", estimated" if n["force_source"] == "estimated" else ""
    planned = "" if n["planned_coverage"] is None else f" (plan: {100 * n['planned_coverage']:.0f} %)"
    f, lanes_speed, closest = n["force"], n["max_tcp_speed_in_lanes"], n["closest_blade_distance"]
    touched = n["dry_run"] and (a["area"] == HIGH).any()
    tiles = [(("passed by the blade" if n["dry_run"] else f"wiped{guess}") + planned, f"{100 * n['coverage']:.0f} %"),
             (f"mean force in the lanes ({f['min']:.0f} to {f['max']:.0f} N)" if f else f"largest force{guess}",
              f"{f['mean']:.1f} N" if f else "not known" if n["peak_force"] is None else f"{n['peak_force']:.1f} N"),
             ("the blade touched the surface", "CONTACT") if touched else
             ("closest to /window, not measured", "-" if closest is None else f"{1000 * closest:.0f} mm") if n["dry_run"] else
             (f"of the lane time in {BAND[0]:.0f}-{BAND[1]:.0f} N{guess}", f"{100 * f['share_in_band']:.0f} %" if f else "not known"),
             (f"mm/s in the lanes, {1000 * n['max_tcp_speed']:.0f} overall", "-" if lanes_speed is None else f"{1000 * lanes_speed:.0f}"),
             (f"min:s, {len(n['lanes'])} lane{'s' * (len(n['lanes']) != 1)}", f"{int(n['duration'] // 60)}:{int(n['duration'] % 60):02d}")]
    for i, (label, value) in enumerate(tiles):
        fig.text(0.05 + 0.185 * i, top(1.6 + extra), value, fontsize=26, weight="bold", color=BAD_COLOR if value == "CONTACT" else INK)
        fig.text(0.05 + 0.185 * i, top(1.82 + extra), label, fontsize=10.5, color=MUTED)
    draw_map(fig.add_subplot(grid[:, 0]), n, a)
    ax_f = fig.add_subplot(grid[0, 1])
    draw_times([ax_f, fig.add_subplot(grid[1, 1], sharex=ax_f), fig.add_subplot(grid[2, 1], sharex=ax_f)], info, n, a)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def draw_gif(path, n, a, fps=10, max_seconds=10, size=(600, 500)):
    """The arm replayed in MuJoCo in front of the recorded surface (not the scene's own window), with the wiped area."""
    import viz  # selects EGL, so before mujoco
    import mujoco
    import simlib

    m, d = simlib.load_scene()
    body = m.body("window").id
    m.geom_rgba[m.geom_bodyid == body, 3] = 0
    m.site_rgba[m.site_bodyid == body, 3] = 0
    base, window, t = d.body("link_base"), a["window"], a["t"]
    R = base.xmat.reshape(3, 3) @ window.rotation

    def box(u, v, half_u, half_v, rgba, lift, half_thickness=0.0005):
        """A thin box on the surface, `lift` metres in front of it."""
        p = viz.to_world(d, window.to_frame(u, v) + lift * window.normal)

        def draw(scene):
            if scene.ngeom < scene.maxgeom:
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([half_u, half_v, half_thickness]), p,
                                    R.ravel(), np.array(rgba, np.float32))
                scene.ngeom += 1
        return draw

    glass = (0.97, 0.97, 0.97, 1) if window.kind == "board" else (0.6, 0.8, 0.95, 0.35)
    surface = [box(0, 0, window.width / 2, window.height / 2, glass, -0.003, 0.003),
               viz.polyline(viz.to_world(d, window.corners()), (0.55, 0.55, 0.6, 1), 0.012, closed=True)]
    centre = viz.to_world(d, window.position)
    view = dict(lookat=0.6 * centre + 0.4 * (base.xpos + [0, 0, 0.45]), distance=1.65 * max(1.0, np.hypot(window.width, window.height)),
                azimuth=-40.0, elevation=-15.0)

    speedup = max(1, math.ceil((t[-1] - a["begin"]) / max_seconds))
    times = np.arange(a["begin"], t[-1], speedup / fps)
    frames, trail, last = [], [], None
    names = {lane["index"]: f"lane {lane['number']}" + (f" of {lane['total']}" if lane["total"] else "") for lane in n["lanes"]}
    font = ImageFont.load_default(18)
    renderer = viz.SceneRenderer(m, *size)
    renderer.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0          # 2-3 x faster without a GPU
    shown = int(np.searchsorted(t, a["begin"]))
    for k, i in enumerate(np.searchsorted(t, [*times, t[-1]])):
        for j in range(shown, i + 1):                          # the area wiped since the last frame, in pieces of 1 cm
            if not a["wiped"][j]:
                last = None
            elif last is None:
                last = j
            elif np.linalg.norm(a["rel"][j, :2] - a["rel"][last, :2]) > 0.01:
                (u0, v0), (u1, v1) = a["rel"][last, :2], a["rel"][j, :2]
                color = COLORS[int(np.median(a["level"][last:j + 1]))]
                trail.append(box((u0 + u1) / 2, (v0 + v1) / 2, BLADE_LENGTH / 2, abs(v1 - v0) / 2,
                                 (*matplotlib.colors.to_rgb(color), 0.55), 0.001))
                last = j
        shown = i + 1
        d.qpos[:7] = a["q"][i]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        img = Image.fromarray(renderer.render(d, view, surface + trail))
        text = f"{t[i]:5.1f} s   x{speedup}   " + (names.get(a["lane"][i], f"lane {a['lane'][i] + 1}") if a["lane"][i] >= 0 else "transfer")
        if np.isfinite(a["force"][i]):
            text += f"   {max(a['force'][i], 0):4.1f} N"
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, size[0], 30), fill="white")
        draw.text((10, 5), text, fill=INK, font=font)
        if k == len(times):
            draw.text((size[0] - 10, 5), n["result"], fill=INK if n["result"] == DONE else BAD_COLOR, font=font, anchor="ra")
        frames.append(img)
    renderer.close()
    palette = frames[-1].quantize(96)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                   duration=[round(1000 / fps)] * (len(frames) - 1) + [2500])


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    os.environ.setdefault("MUJOCO_GL", "egl")                  # before anything imports mujoco
    folder = Path(sys.argv[1]).resolve()
    if not (folder / "run.json").is_file():                    # the report is written into it: nothing but a run folder
        raise SystemExit(f"run_report: {folder} is not the folder of a recorded run (no run.json)")
    info, data = load_run(folder, TOOL_XML)
    numbers, arrays = analyse(info, data)
    (folder / "report.json").write_text(json.dumps(numbers, indent=1))
    draw_page(folder / "report.png", info, numbers, arrays)
    print(json.dumps({k: v for k, v in numbers.items() if k != "lanes"}, indent=1))
    print("saved", folder / "report.png", flush=True)
    draw_gif(folder / "run.gif", numbers, arrays)
    print("saved", folder / "run.gif")


if __name__ == "__main__":
    main()

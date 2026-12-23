#!/usr/bin/env python3
"""What happened in a wiping run: python run_report.py <run folder>   (written by run_recorder, format in run_log.py)

Writes into the folder: report.png (one page), report.json (the numbers), run.gif (the arm replayed in MuJoCo).

How it is counted (from the last WAIT_CONFIRM on: the search for the window before it is not shown)
  lane      the state is LANE and the blade slides down the surface at the planned depth: TCP within LANE_TOL of
            press_depth, moving down. So approach and retract do not count, nor does a lane that is only commanded.
  contact   force above a threshold near the surface: the simulated force if recorded, else the estimate (averaged over
            EST_WINDOW, it is noisy), else unknown: then the lanes are taken as wiped and the report says so.
  wiped     area swept by the blade during contact in the state LANE; in a dry run (press_depth < 0) during the lanes.
  force     statistics over the lanes, so a blade that loses the surface in a lane counts as 0 N and is not left out.
"""
import json
import math
import os
from pathlib import Path
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ros_ws" / "src" / "window_washer"))
from window_washer.run_log import load_run, window_from_dict  # noqa: E402
from window_washer.strokes import BLADE_LENGTH  # noqa: E402
from window_washer.topics import DONE, STOP_TOPIC, STOPPED, WAIT_CONFIRM  # noqa: E402

TOOL_XML = ROOT / "sim" / "xarm7_window_head" / "mjcf" / "xarm7_tool.xml"
BAND = (15.0, 25.0)            # [N] the wanted force
CONTACT_TRUE, CONTACT_EST = 1.0, 5.0       # [N] contact threshold for the simulated force and for the estimate
EST_WINDOW = 0.25              # [s]
NEAR = 0.03                    # [m] farther from the surface nothing counts as contact (the estimate feels fast motions)
LANE_TOL = 0.005               # [m]
SLIDE_SPEED = 0.01             # [m/s] slower is pressing on or lifting off, not wiping
EDGE = 0.1                     # [s]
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


def swept(window, ends, mask):
    """Boolean map (row 0 = top, column 0 = left as seen from the robot) of the area the blade sweeps while mask holds.
    ends: (n, 2, 3) both blade ends in window coordinates."""
    w, h = round(window.width * PIXELS), round(window.height * PIXELS)
    img = Image.new("1", (w, h))
    draw = ImageDraw.Draw(img)
    px = np.stack([ends[..., 0] * PIXELS + w / 2, h / 2 - ends[..., 1] * PIXELS], axis=-1) - 0.5
    for i in np.flatnonzero(mask[:-1] & mask[1:]):
        draw.polygon([*map(tuple, (px[i, 0], px[i, 1], px[i + 1, 1], px[i + 1, 0]))], fill=1)
    return np.array(img)


def best_force(true, est):
    """(source, force, contact threshold): the simulated force if it was recorded, else the estimate, else nothing."""
    if np.isfinite(true).any():
        return "simulated", true, CONTACT_TRUE
    if np.isfinite(est).any():
        return "estimated", est, CONTACT_EST
    return None, np.full(len(true), np.nan), np.nan


def find_problems(info, n, a):
    """What a person has to know first, as short sentences."""
    source, dry, peak, fastest = a["source"], n["dry_run"], n["peak_force"], n["max_tcp_speed"]
    max_force, max_speed = (info["parameters"].get(k, np.inf) for k in ("max_contact_force", "max_tcp_speed"))
    problems = []
    if info["result"] != DONE:
        problems.append("; ".join([info["result"], *info["reasons"]]))
    if info["plan"]["press_depth"] is None:
        problems.append("press_depth of the plan is not in the record, taken from the motion")
    if not dry and source is None:
        problems.append("no force data: contact is assumed in the lanes, not measured")
    touch = a["contact"] & (dry | (a["lane"] < 0))
    if touch.any() and (dry or source == "simulated"):         # between lanes the estimate is too rough to say this
        problems.append(f"the blade touched the surface {'in a dry run' if dry else 'between the lanes'}: "
                        f"{source} force up to {a['force'][touch].max():.0f} N")
    lost = np.mean(~a["contact"][a["inside"]]) if a["inside"].any() and source and not dry else 0
    if lost > 0.01:
        what = "no contact" if source == "simulated" else f"estimated force below {a['threshold']:.0f} N"
        problems.append(f"{what} in {100 * lost:.0f} % of the lane time")
    if peak is not None and peak > max_force:
        problems.append(f"{source} force up to {peak:.0f} N, the limit is {max_force:.0f} N")
    if fastest > 1.05 * max_speed:
        problems.append(f"TCP speed up to {1000 * fastest:.0f} mm/s, the limit is {1000 * max_speed:.0f} mm/s")
    if not n["lanes"]:
        problems.append("no lane was wiped")
    return problems


def analyse(info, data):
    """(numbers for report.json, arrays for the pictures)"""
    confirmed = [t for t, text in info["events"] if text.startswith(WAIT_CONFIRM)]
    if confirmed:
        data = {k: x[data["t"] >= confirmed[-1]] for k, x in data.items()}
    if len(data["t"]) < 10 or info["window"] is None:
        raise SystemExit(f"run_report: no motion in front of a window in this run: {'; '.join([info['result'], *info['reasons']])}")
    window, t = window_from_dict(info["window"]), data["t"]
    rel = (data["tcp_pos"] - window.position) @ window.rotation            # u, v, distance to the surface
    half_blade = BLADE_LENGTH / 2 * data["tcp_rot"][:, :, 0] @ window.rotation
    ends = np.stack([rel - half_blade, rel + half_blade], axis=1)
    v = velocity(t, rel)
    speed = np.linalg.norm(v, axis=1)
    lane = (data["lane"] >= 0) & (v[:, 1] < -SLIDE_SPEED)
    press_depth = info["plan"]["press_depth"]
    if press_depth is None:
        press_depth = -float(np.median(rel[lane, 2])) if lane.any() else 0.0
    dry = press_depth < 0
    lane &= np.abs(rel[:, 2] + press_depth) < LANE_TOL

    est = smooth(t, data["force_est"], EST_WINDOW)
    source, force, threshold = best_force(data["force_true"], est)
    lanes = []
    for k in np.unique(data["lane"][lane]):
        i = np.flatnonzero(lane & (data["lane"] == k))
        f = force[i][np.isfinite(force[i])]
        lanes.append(dict(index=int(k), u=float(np.median(rel[i, 0])), v_top=float(rel[i[0], 1]), v_bottom=float(rel[i[-1], 1]),
                          t_start=float(t[i[0]]), t_end=float(t[i[-1]]), mean_force=float(f.mean()) if len(f) else None))
    near = rel[:, 2] < NEAR
    contact = near & (np.nan_to_num(force) > threshold) if source else lane & (not dry)
    level = np.digitize(np.nan_to_num(force), BAND)                        # LOW, IN_BAND or HIGH
    in_state = data["lane"] >= 0
    wiped = lane if dry else contact & in_state
    # -1 = not wiped; where lanes overlap, the pass with the right force counts
    area = np.full(swept(window, ends, wiped).shape, -1)
    for k in (LOW, HIGH, IN_BAND):
        area[swept(window, ends, wiped & (level == k))] = k
    # the statistics over the lanes leave out the EDGE seconds in which the blade is pressed on and lifted off
    inside = lane & (np.interp(t - EDGE, t, lane) == 1) & (np.interp(t + EDGE, t, lane) == 1)
    f = force[inside & np.isfinite(force)]
    stats = None
    if len(f) and not dry:
        stats = dict(source=source, mean=float(f.mean()), min=float(f.min()), max=float(f.max()), std=float(f.std()),
                     share_in_band=float((level[inside & np.isfinite(force)] == IN_BAND).mean()))
    above = np.all(np.abs(ends[..., :2]) < [window.width / 2 + FRAME, window.height / 2 + FRAME], axis=2)
    closest = float(ends[..., 2][above].min()) if above.any() else None      # not beside the window
    where = np.isfinite(force) & (near | (source == "simulated"))              # in the air the estimate means nothing
    peak = float(force[where].max()) if where.any() else None

    numbers = dict(start=info["start"], result=info["result"], reasons=info["reasons"], dry_run=dry,
                   press_depth=press_depth, duration=float(t[-1] - t[0]), coverage=float((area >= 0).mean()),
                   planned_coverage=info["plan"]["coverage"], plan_notes=info["plan"]["notes"],
                   force=stats, peak_force=peak, closest_blade_distance=closest, max_tcp_speed=float(speed.max()),
                   max_tcp_speed_in_lanes=float(speed[inside].max()) if inside.any() else None, lanes=lanes)
    arrays = dict(window=window, t=t, q=data["q"], lane=data["lane"], rel=rel, speed=speed, est=est, force=force,
                  source=source, threshold=threshold, wiped=wiped, level=level, area=area, contact=contact, inside=inside)
    numbers["problems"] = find_problems(info, numbers, arrays)
    return numbers, arrays


def draw_map(ax, n, a):
    w, h = a["window"].width, a["window"].height
    tint = lambda color: 0.45 * np.array(matplotlib.colors.to_rgb(color)) + 0.55
    rgb = np.array([tint(c) for c in COLORS] + [(0.94,) * 3])[a["area"]]       # -1 (not wiped) is the last colour
    ax.imshow(rgb, extent=(-w / 2, w / 2, -h / 2, h / 2), interpolation="nearest")
    for lane in n["lanes"]:
        ax.annotate("", (lane["u"], lane["v_bottom"]), (lane["u"], lane["v_top"]), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
        ax.text(lane["u"], h / 2 + 0.012, str(lane["index"]), ha="center", va="bottom", fontsize=12, color=INK)
    if n["force"]:
        labels = [f"below {BAND[0]:.0f} N", f"{BAND[0]:.0f}-{BAND[1]:.0f} N", f"above {BAND[1]:.0f} N", "not wiped"]
    else:
        labels = ["passed by the blade" if n["dry_run"] else "passed by the blade, force unknown", None, None, "not passed"]
    ax.legend(handles=[matplotlib.patches.Patch(color=c, label=s) for c, s in zip([*map(tint, COLORS), "0.94"], labels, strict=True) if s],
              loc="upper center", bbox_to_anchor=(0.5, 0), borderaxespad=4.2, ncols=4, frameon=False, fontsize=10, handlelength=1.2, columnspacing=1.2)
    ax.set_title(f"{'Board' if a['window'].kind == 'board' else 'Window'} {w:.2f} x {h:.2f} m, seen from the robot", pad=24, fontsize=12, color=INK)
    ax.set_xlabel("m from the centre", color=MUTED)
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
        ax.set_xlim(t[0], t[-1])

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
    top = max(40.0, 1.1 * (n["peak_force"] or 0))
    ax_f.set_ylim(-2, top)
    if "max_contact_force" in limits:
        reference(ax_f, limits["max_contact_force"], "limit")
    for lane in n["lanes"]:
        ax_f.text((lane["t_start"] + lane["t_end"]) / 2, 5, str(lane["index"]), ha="center", va="center", fontsize=12, color=INK,
                  bbox=dict(facecolor="0.96", edgecolor="none", pad=1.5))
    title(ax_f, "Force on the surface, N")

    ax_v.plot(t, 1000 * a["speed"], color=INK, lw=1.4)
    if "max_tcp_speed" in limits:
        reference(ax_v, 1000 * limits["max_tcp_speed"], "limit")
    ax_v.set_ylim(0)
    title(ax_v, "TCP speed, mm/s")

    target = -1000 * n["press_depth"]
    ax_d.plot(t, 1000 * a["rel"][:, 2], color=INK, lw=1.4)
    ax_d.axhline(0, color=MUTED, lw=1.2)
    reference(ax_d, target, f"planned {target:.0f}")
    ax_d.set_ylim(min(-10, target - 10), max(40, 2 * target))
    title(ax_d, "TCP distance to the surface, mm (below 0: pressed in)")
    ax_d.set_xlabel("s", color=MUTED)


def draw_page(path, info, n, a):
    fig = plt.figure(figsize=(15, 9.4), facecolor="white")
    grid = fig.add_gridspec(3, 2, width_ratios=(1, 1.45), left=0.05, right=0.925, top=0.735, bottom=0.115, wspace=0.13, hspace=0.42)
    kind = f"Dry run, {-1000 * n['press_depth']:.0f} mm off the surface" if n["dry_run"] else f"Wiping run, {1000 * n['press_depth']:.0f} mm press depth"
    fig.text(0.05, 0.945, f"{kind}: {n['result']}", fontsize=20, weight="bold", color=INK)
    fig.text(0.945, 0.945, info["start"], fontsize=12, color=MUTED, ha="right")
    text = textwrap.fill("! " + "   ! ".join(n["problems"]) if n["problems"] else "no problems", 160)
    fig.text(0.05, 0.935, text, fontsize=12, va="top", color=BAD_COLOR if n["problems"] else MUTED)
    if n["plan_notes"]:
        fig.text(0.05, 0.91 - 0.022 * text.count("\n"), f"plan: {n['plan_notes']}", fontsize=11, va="top", color=MUTED)
    planned = "" if n["planned_coverage"] is None else f" (plan: {100 * n['planned_coverage']:.0f} %)"
    f, lanes_speed = n["force"], n["max_tcp_speed_in_lanes"]
    peak = n["peak_force"]
    closest = "-" if n["closest_blade_distance"] is None else f"{1000 * n['closest_blade_distance']:.0f} mm"
    tiles = [(("passed by the blade" if n["dry_run"] else "of the surface wiped") + planned, f"{100 * n['coverage']:.0f} %"),
             (f"mean force in the lanes ({f['min']:.0f} to {f['max']:.0f} N)" if f else "largest force on the surface",
              f"{f['mean']:.1f} N" if f else "-" if peak is None else f"{peak:.1f} N"),
             ("closest to the surface", closest) if n["dry_run"] else
             (f"of the lane time in {BAND[0]:.0f}-{BAND[1]:.0f} N", f"{100 * f['share_in_band']:.0f} %" if f else "-"),
             (f"mm/s in the lanes ({1000 * n['max_tcp_speed']:.0f} elsewhere)", "-" if lanes_speed is None else f"{1000 * lanes_speed:.0f}"),
             (f"min:s, {len(n['lanes'])} lane{'s' * (len(n['lanes']) != 1)}", f"{int(n['duration'] // 60)}:{int(n['duration'] % 60):02d}")]
    for i, (label, value) in enumerate(tiles):
        fig.text(0.05 + 0.185 * i, 0.835, value, fontsize=26, weight="bold", color=INK)
        fig.text(0.05 + 0.185 * i, 0.81, label, fontsize=10.5, color=MUTED)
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

    speedup = max(1, math.ceil((t[-1] - t[0]) / max_seconds))
    times = np.arange(t[0], t[-1], speedup / fps)
    frames, trail, last = [], [], None
    font = ImageFont.load_default(18)
    renderer = viz.SceneRenderer(m, *size)
    renderer.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0          # 2-3 x faster without a GPU
    shown = 0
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
        text = f"{t[i]:5.1f} s   x{speedup}   " + (f"lane {a['lane'][i]}" if a["lane"][i] >= 0 else "transfer")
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

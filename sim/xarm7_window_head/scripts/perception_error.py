#!/usr/bin/env python3
"""How precisely the camera finds windows and boards: random scenes, seen from the view poses by the simulated D435i.

    python3 perception_error.py                                   # exact labels ("oracle"), 24 windows and 24 boards
    python3 perception_error.py --model surface_seg.onnx          # the same with the trained segmentation
    python3 perception_error.py --depth-scale 1.01                # systematic errors of a real camera; also --mount-deg, --pitch-deg,
                                                                  # --shift-mm: how the camera really sits on its bracket
    python3 perception_error.py --scene 1003 --picture out.png    # what the camera sees in one scene of the table

Prints one line per scene and a summary. "normal" is the largest error of the surface along its normal, over the four corners: it
decides about the contact force. "outside" is how far the worst edge reaches over the true surface, towards the frame. Depth has the random noise of a D435i (cv/synth.py), nothing else, unless asked for.
Rendered on the CPU, one process per scene.
"""
import argparse, math, multiprocessing, os, sys, tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "cv"), str(ROOT / "sim" / "xarm7_window_head" / "scripts"), str(ROOT / "ros_ws" / "src" / "window_washer")]
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

import simlib  # noqa: E402
import synth  # noqa: E402
from classes import overlay  # noqa: E402
from make_scene import make_scene  # noqa: E402
from window_washer.surface_detector import SurfaceDetector, View, load_segmentation  # noqa: E402
from window_washer.window import Window  # noqa: E402
from window_washer.window_error import axis_angle_matrix  # noqa: E402

POC = yaml.safe_load((ROOT / "ros_ws/src/window_washer/config/poc.yaml").read_text())["/**"]["ros__parameters"]
VIEW_POSES = np.reshape(POC["view_poses"], (-1, 7))
OPTICAL = np.diag([1.0, -1.0, -1.0])        # MuJoCo camera (x right, y up, z back) -> optical frame (x right, y down, z forward)


def random_scene(seed):
    """Arguments of make_scene: seeds below 1000 are windows, the others boards."""
    rng = np.random.default_rng(seed)
    return dict(kind="window" if seed < 1000 else "board", distance=rng.uniform(0.6, 0.9), width=rng.uniform(0.5, 1.2),
                height=rng.uniform(0.5, 1.2), center_height=rng.uniform(0.35, 0.55), offset_y=rng.uniform(-0.08, 0.08),
                yaw_deg=rng.uniform(-10, 10), tilt_deg=rng.uniform(-3, 3))


def look(m, d, q, rng, segment=None, depth_scale=1.0, mount=None, shift=0.0):
    """(View from the arm pose q with depth noise, colour image). mount, shift: error of the camera's orientation on the flange (3x3)
    and of its place, to the right in the picture [m], unknown to the detector."""
    d.qpos[:] = 0
    d.qpos[:7] = q
    mujoco.mj_forward(m, d)
    rgb, depth, label = synth.render_rgbd(m, d, "depth_camera")
    depth = np.round(1000 * synth.add_depth_noise(depth, rng)) / 1000 * depth_scale     # 16UC1 has whole mm
    camera, base = d.cam("depth_camera"), d.body("link_base")
    B = base.xmat.reshape(3, 3)
    R = B.T @ camera.xmat.reshape(3, 3) @ OPTICAL
    R = R if mount is None else R @ mount
    return View(segment(rgb, R) if segment else label, depth, synth.colour_intrinsics(), R,
                B.T @ (camera.xpos - base.xpos) + shift * R[:, 0]), rgb


def observe(scene, seed=0, model=None, frame_lip=None, depth_scale=1.0, mount_deg=0.0, pitch_deg=0.0, shift_mm=0.0):
    """Go through the view poses in make_scene(**scene) -> (true Window, [(view, rgb, detect() after it), ...]). Needs a process of
    its own: one renderer each."""
    rng = np.random.default_rng([seed, 1])
    with tempfile.TemporaryDirectory() as folder:
        paths = make_scene(folder, **scene)
        m, d = simlib.load_scene(paths.mjcf)
        true = Window.from_yaml(paths.window)
    detector = SurfaceDetector(POC["frame_lip"] if frame_lip is None else frame_lip)
    segment = load_segmentation(model) if model else None
    mount = axis_angle_matrix(rng.normal(size=3), math.radians(mount_deg)) @ axis_angle_matrix([1, 0, 0], math.radians(pitch_deg))
    seen = []
    for q in VIEW_POSES:
        view, rgb = look(m, d, q, rng, segment, depth_scale, mount, shift_mm / 1000)
        detector.add(view)
        seen.append((view, rgb, detector.detect()))
    return true, seen


def compare(found, true):
    """Errors in mm and deg: normal (largest over the corners), shift of the centre along the surface, angle, width, height."""
    along = lambda p: (p - true.position) @ true.rotation
    return (1000 * np.abs(along(found.corners())[:, 2]).max(), 1000 * np.hypot(*along(found.position)[:2]),
            math.degrees(math.acos(min(1.0, found.normal @ true.normal))), 1000 * (found.width - true.width), 1000 * (found.height - true.height))


def outside(found, true):
    """How far the surface found reaches over the true one at the worst edge [mm]: there the blade would meet the frame."""
    corners = (found.corners() - true.position) @ true.rotation
    return 1000 * max(np.abs(corners[:, 0]).max() - true.width / 2, np.abs(corners[:, 1]).max() - true.height / 2)


def run(job):
    """One scene of the table -> (its name, text of the detector, errors or None)."""
    seed, args = job
    scene = random_scene(seed)
    true, seen = observe(scene, seed, args.model, args.frame_lip, args.depth_scale, args.mount_deg, args.pitch_deg, args.shift_mm)
    window, text = seen[-1][2]
    if args.picture:
        picture(args.picture, seen, true)
    name = (f"{seed:5d} {true.kind:6s} {true.width:.2f} x {true.height:.2f} m, {scene['distance']:.2f} m away, yaw {scene['yaw_deg']:+3.0f}, "
            f"tilt {scene['tilt_deg']:+2.0f}")
    if window is not None and window.kind != true.kind:
        return name, "WRONG KIND " + text, (np.inf,) * 6
    return name, text, (*compare(window, true), outside(window, true)) if window is not None else None


def picture(path, seen, true):
    """Every view with its labels, the true outline (white), the found one (red dashes) and what the detector said after it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.2))
    found = seen[-1][2][0]
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, (view, rgb, (window, text))) in enumerate(zip(axes.flat, seen, strict=False)):
        ax.imshow(overlay(rgb, view.label, 0.4))
        for w, style in ((true, "w-"), (found, "r--")):
            if w is None:
                continue
            c = w.corners()[[0, 1, 2, 3, 0]]
            line = np.concatenate([a + np.linspace(0, 1, 100)[:, None] * (b - a) for a, b in zip(c[:-1], c[1:], strict=True)])
            p = (line - view.p) @ view.R
            p = p[p[:, 2] > 0.05]
            fx, fy, cx, cy = view.K
            u, v = fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy
            ok = (u > 0) & (u < rgb.shape[1] - 1) & (v > 0) & (v < rgb.shape[0] - 1)
            ax.plot(np.where(ok, u, np.nan), np.where(ok, v, np.nan), style, lw=1.6)
        text = text if window is None else "FOUND: " + text.replace(" (compare with a tape measure)", "").replace(", of", "\nof").replace(", centre", "\ncentre").replace("; ", "\n")
        ax.set_title(f"after view {i + 1}: {text}", fontsize=10)
    axes.flat[-1].text(0, 0.5, "white line: true outline\nred dashes: outline found after the last view\ncolours: class of every pixel", fontsize=12,
                       va="center", transform=axes.flat[-1].transAxes)
    fig.tight_layout()
    fig.savefig(path, dpi=75)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=24, help="windows and as many boards")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", help="ONNX segmentation instead of the exact labels")
    ap.add_argument("--frame-lip", type=float, help="the detector's frame_lip (default: poc.yaml; the scenes have 0.015)")
    ap.add_argument("--depth-scale", type=float, default=1.0, help="systematic error of the depth, 1.01 = 1 %% too far")
    ap.add_argument("--mount-deg", type=float, default=0.0, help="camera turned on its mount about a random axis, unknown to the detector")
    ap.add_argument("--pitch-deg", type=float, default=0.0, help="the same about its x axis (up / down in the picture), the hardest to notice")
    ap.add_argument("--shift-mm", type=float, default=0.0, help="camera shifted sideways on its mount, to the right in the picture")
    ap.add_argument("--scene", type=int, help="only this scene of the table")
    ap.add_argument("--picture", help="with --scene: save the views")
    args = ap.parse_args()
    seeds = [args.scene] if args.scene is not None else [*range(args.n), *range(1000, 1000 + args.n)]
    results = {}
    with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:   # one renderer per process
        for seed, (name, text, errors) in zip(seeds, pool.imap(run, [(s, args) for s in seeds], chunksize=1), strict=True):
            results.setdefault("window" if seed < 1000 else "board", []).append(errors)
            numbers = "" if errors is None else "normal {:.1f} mm, along {:.1f} mm, {:.2f} deg, size {:+.1f} {:+.1f} mm, outside {:+.1f} mm; ".format(*errors)
            print(f"{name}: {numbers}{text}", flush=True)
    for kind, errors in results.items():
        found = np.array([e for e in errors if e is not None])
        print(f"{kind}: {len(found)} of {len(errors)} found")
        if len(found):
            table = np.column_stack([found[:, :3], np.abs(found[:, 3:5]).max(1)])
            for label, row in (("mean", table.mean(0)), ("max", table.max(0))):
                print(f"  {label:4s} normal {row[0]:.2f} mm, along the surface {row[1]:.1f} mm, angle {row[2]:.2f} deg, size {row[3]:.1f} mm")
            print(f"  worst edge {found[:, 5].max():+.1f} mm outside the true surface (negative = inside)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Synthetic pictures of windows and whiteboards with exact labels, rendered by MuJoCo; also the simulated D435i (render_rgbd).

    python cv/synth.py --split train --n 4000        # -> data/cv/synth/train/{images,labels,index.csv}; continues after a stop
    python cv/synth.py --split val --sheet sheet.png # contact sheet of that split
    python cv/synth.py --arm --split train --n 900   # -> data/cv/arm/train: the camera on the simulated arm

Every picture is its own random room: a wall with a window and / or a whiteboard (10 % have neither) between pictures, doors,
TVs and cupboards, seen by a D435i colour camera 0.4-2.5 m away, often with the squeegee tool in view as on the arm.
World frame of these rooms: x to the right along the wall, y into the wall (its face is y = 0, the room is y < 0), z up.
Set LIBGL_ALWAYS_SOFTWARE=1 to render on the CPU (as fast, the GPU stays free).
"""
import argparse, csv, io, math, multiprocessing, os, sys, tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "cv"), str(ROOT / "sim" / "xarm7_window_head" / "scripts")]
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

import generate  # noqa: E402
from make_scene import make_scene  # noqa: E402
from classes import BACKGROUND, BOARD_FRAME, BOARD_SURFACE, HEIGHT, WIDTH, WINDOW_FRAME, WINDOW_GLASS, overlay  # noqa: E402

# --------------------------------------------------------------------------------------
# Simulated D435i
# --------------------------------------------------------------------------------------
COLOUR_FOV_V = math.radians(42.5)       # D435i colour stream, 69.4 x 42.5 deg at 16:9; 4:3 images are cropped at the sides
# class of a geom = the first prefix its name starts with, anything else is background; also fits the arm scenes in mjcf/
GEOM_CLASSES = (("glass", WINDOW_GLASS), ("frame_", WINDOW_FRAME), ("board_frame", BOARD_FRAME), ("board_surface", BOARD_SURFACE))
HIDDEN_GROUP = 5                        # geom group the glass is moved to while the depth is rendered
HOME_Q = np.array([-0.62, -0.63, -0.44, 1.36, 1.08, 1.35, -0.69])       # the arm looks at the surface, as home_q in poc.yaml
_renderer = None                        # (model, Renderer, geom classes): several renderers in one process give garbage frames


def colour_intrinsics(width=WIDTH, height=HEIGHT):
    """fx, fy, cx, cy [px] of the colour image, as in a ROS CameraInfo: the centre of the first pixel is (0, 0). The depth image is
    aligned to it."""
    f = height / 2 / math.tan(COLOUR_FOV_V / 2)
    return f, f, (width - 1) / 2, (height - 1) / 2


def geom_classes(model):
    """Class id of every geom, from its name."""
    names = [model.geom(i).name for i in range(model.ngeom)]
    classes = np.array([next((c for p, c in GEOM_CLASSES if n.startswith(p)), BACKGROUND) for n in names], np.uint8)
    if (classes == BOARD_FRAME).any() and not (classes == WINDOW_FRAME).any():
        classes[classes == WINDOW_GLASS] = BOARD_SURFACE            # mjcf/scene_board.xml calls its surface "glass" too
    return classes


def render_rgbd(model, data, camera, width=WIDTH, height=HEIGHT):
    """What a D435i at the MuJoCo camera `camera` (name) sees -> rgb (h, w, 3) uint8, depth (h, w) float32 [m], label (h, w) uint8.

    The view is that of the colour stream (colour_intrinsics), whatever fovy the camera has in the model. Depth is along the
    optical axis and aligned to the colour image; 0 = invalid. As on the real sensor clear glass is not seen: there the depth is
    that of whatever is behind it, or invalid when nothing is within CAMERA["depth_range"]. No noise is added.
    One process can render one model at one size (see _renderer).
    """
    global _renderer
    if _renderer is None:
        model.vis.global_.offwidth, model.vis.global_.offheight = width, height
        _renderer = model, mujoco.Renderer(model, height, width), geom_classes(model)
    rendered_model, r, classes = _renderer
    if rendered_model is not model or (r.width, r.height) != (width, height):
        raise RuntimeError("render_rgbd: one process can render only one model at one image size")
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0            # markers, not things a camera sees
    options.geomgroup[HIDDEN_GROUP] = 0

    def render():
        r.update_scene(data, camera, options)
        for c in r.scene.camera:
            c.frustum_top = c.frustum_near * math.tan(COLOUR_FOV_V / 2)
            c.frustum_bottom, c.frustum_width = -c.frustum_top, 0       # width 0 = from the image's aspect ratio
        return r.render()

    rgb = render().copy()
    r.enable_segmentation_rendering()
    seg = render()
    r.disable_segmentation_rendering()
    is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)      # int(): numpy compares with the enum pixel by pixel in Python
    label = np.where(is_geom, classes[np.where(is_geom, seg[..., 0], 0)], BACKGROUND).astype(np.uint8)

    glass = classes == WINDOW_GLASS
    groups = model.geom_group[glass].copy()
    model.geom_group[glass] = HIDDEN_GROUP
    r.enable_depth_rendering()
    depth = render().copy()
    r.disable_depth_rendering()
    model.geom_group[glass] = groups
    near, far = generate.CAMERA["depth_range"]
    depth[(depth < near) | (depth > far)] = 0
    return rgb, depth, label


def add_depth_noise(depth, rng):
    """Depth image of render_rgbd with the random error of a D435i; invalid pixels (0) stay invalid.

    Intel's formula (Best-Known-Methods for Tuning RealSense D4xx): RMS = distance^2 * subpixel / (focal length * baseline) with
    0.08 px, 50 mm and the 848 px wide depth image: 0.9 mm at 0.5 m, 3.6 mm at 1 m. The systematic error of a real camera
    (depth scale, calibration) comes on top; it is not in here.
    """
    focal = 848 / 2 / math.tan(math.radians(generate.CAMERA["depth_fov_deg"][0]) / 2)
    return depth + rng.normal(size=depth.shape).astype(np.float32) * depth ** 2 * (0.08 / (focal * 0.050))


# --------------------------------------------------------------------------------------
# Procedural textures: (h, w, 3) uint8, row 0 at the top
# --------------------------------------------------------------------------------------
def pick(rng, *options):
    return options[rng.integers(len(options))]


def noise(rng, h, w, cells):
    """Smooth random field in 0..1 with about `cells` blobs across."""
    grid = rng.random((max(2, round(cells * h / w)), max(2, cells)), np.float32)
    return np.asarray(Image.fromarray(grid).resize((w, h), Image.BICUBIC)).clip(0, 1)


def fractal(rng, h, w, cells):
    return sum(noise(rng, h, w, cells * 2 ** k) / 2 ** k for k in range(4)) / 1.875


def colour(rng, lo=0.0, hi=1.0, saturation=0.25):
    """Random RGB in 0..1: brightness lo..hi, mostly greyish."""
    return np.clip(rng.uniform(lo, hi) * (1 + rng.uniform(-1, 1, 3) * saturation), 0, 1)


def to_image(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def rgb255(c):
    return tuple(int(255 * v) for v in np.clip(c, 0, 1))


def wall_texture(rng):
    """One 2 x 2 m tile: paint, plaster, wallpaper, bricks, tiles or wood panels."""
    n = 512
    base = colour(rng, 0.35, 0.97, pick(rng, 0.05, 0.1, 0.35))
    a = base * (1 + rng.uniform(0.01, 0.12) * (fractal(rng, n, n, int(rng.integers(3, 40)))[..., None] - 0.5))
    kind = rng.random()
    y, x = np.mgrid[:n, :n]
    if kind < 0.12:                                                     # wallpaper: stripes or a repeated blob
        p = int(pick(rng, 16, 32, 64))
        m = (x // p % 2) if rng.random() < 0.5 else ((x % (2 * p) - p) ** 2 + (y % (2 * p) - p) ** 2 < (p * 0.6) ** 2)
        a = np.where(m[..., None], a * rng.uniform(0.8, 1.1), a)
    elif kind < 0.30:                                                   # bricks or tiles with joints
        bh = int(pick(rng, 16, 32, 64)); bw = bh * int(pick(rng, 1, 2, 4))
        row = y // bh
        xs = x + (row % 2) * (bw // 2 if rng.random() < 0.6 else 0)
        tone = rng.uniform(0.85, 1.1, (n // bh + 1, 64))[row, xs // bw % 64]
        joint = (y % bh < 2) | (xs % bw < 2)
        a = np.where(joint[..., None], colour(rng, 0.4, 0.9, 0.05), a * tone[..., None])
    elif kind < 0.36:                                                   # wood panels
        a = wood(rng, n, n) * np.where(x % 64 < 2, 0.5, 1.0)[..., None]
    return to_image(a)


def wood(rng, h, w):
    base = np.array(pick(rng, (0.55, 0.36, 0.2), (0.75, 0.58, 0.4), (0.35, 0.22, 0.13), (0.8, 0.7, 0.55)))
    grain = np.asarray(Image.fromarray(rng.random((8, w // 4), np.float32)).resize((w, h), Image.BICUBIC))
    return base * (0.75 + 0.4 * grain[..., None])


def outside(rng, kind=None):
    """What is behind a window (also used for paintings and TV pictures)."""
    h, w = 512, 768
    kind = kind or pick(rng, "sky", "town", "town", "garden", "garden", "room", "room", "night", "white")
    t = np.linspace(0, 1, h)[:, None, None]
    if kind == "white":                                                 # overexposed daylight or frosted glass
        a = colour(rng, 0.75, 1.0, 0.06) * (0.85 + 0.2 * noise(rng, h, w, 3)[..., None])
        return to_image(a)
    if kind == "room":                                                  # another room, from nearly black to lit
        light = pick(rng, 0.06, 0.15, 0.35, 0.8)
        a = np.ones((h, w, 1)) * colour(rng, 0.5, 1.0) * (1.1 - 0.4 * t)
        im = to_image(a * light); dr = ImageDraw.Draw(im)
        for _ in range(rng.integers(3, 10)):                            # furniture, doors, lamps
            x, y = rng.uniform(0, w), rng.uniform(0.2 * h, h)
            bw, bh = rng.uniform(20, 250), rng.uniform(20, 250)
            dr.rectangle((x, y, x + bw, y + bh), fill=rgb255(colour(rng, 0.1, 1.0, 0.5) * light))
        if rng.random() < 0.5:
            x, y, s = rng.uniform(0, w), rng.uniform(0, h / 2), rng.uniform(5, 30)
            dr.ellipse((x - s, y - s, x + s, y + s), fill=(255, 244, 214))
        return im.filter(ImageFilter.GaussianBlur(rng.uniform(0, 4)))
    top, low = pick(rng, ((0.25, 0.5, 0.9), (0.75, 0.87, 0.98)), ((0.6, 0.65, 0.7), (0.85, 0.87, 0.9)),
                    ((0.45, 0.45, 0.6), (0.98, 0.7, 0.45)), ((0.5, 0.72, 0.95), (0.95, 0.96, 0.98)))
    if kind == "night":
        top, low = (0.01, 0.01, 0.04), (0.06, 0.06, 0.12)
    a = np.array(top) * (1 - t) + np.array(low) * t
    clouds = np.clip(fractal(rng, h, w, int(rng.integers(2, 7))) * 2.5 - 1, 0, 1)[..., None] * rng.uniform(0, 0.9)
    a = a * (1 - clouds) + clouds * np.array((0.95, 0.95, 0.97)) * (0.05 if kind == "night" else 1)
    if kind == "sky":
        return to_image(a)
    horizon = int(h * rng.uniform(0.35, 0.75))
    if kind == "garden":
        for k in range(3):                                              # tree lines, nearer = lower and more contrast
            edge = horizon + k * h * 0.12 - noise(rng, 1, w, int(rng.integers(4, 20))) * h * 0.3 / (k + 1)
            green = np.array((rng.uniform(0.1, 0.45), rng.uniform(0.3, 0.55), rng.uniform(0.08, 0.25)))
            a = np.where((np.arange(h)[:, None] > edge)[..., None], green * (0.45 + 0.9 * fractal(rng, h, w, 24)[..., None]), a)
        im = to_image(np.broadcast_to(a, (h, w, 3)))
        dr = ImageDraw.Draw(im)
        for _ in range(rng.integers(0, 4)):                             # trunks
            x, bw = rng.uniform(0, w), rng.uniform(5, 30)
            dr.rectangle((x, rng.uniform(0, horizon), x + bw, h), fill=rgb255(colour(rng, 0.1, 0.35)))
        return im.filter(ImageFilter.GaussianBlur(rng.uniform(0, 2)))
    im = to_image(np.broadcast_to(a, (h, w, 3)))                         # town, by day or night
    dr = ImageDraw.Draw(im)
    x = -20.0
    while x < w:
        bw, y0 = rng.uniform(50, 260), horizon - rng.uniform(-0.1, 0.45) * h
        c = colour(rng, 0.3, 0.9, 0.3) * (0.08 if kind == "night" else 1)
        dr.rectangle((x, y0, x + bw, h), fill=rgb255(c))
        dx, dy = rng.uniform(12, 40), rng.uniform(14, 45)
        for yy in np.arange(y0 + dy / 2, h, dy):
            for xx in np.arange(x + dx / 3, x + bw - dx / 2, dx):
                lit = kind == "night" and rng.random() < 0.35
                dr.rectangle((xx, yy, xx + dx * 0.5, yy + dy * 0.55),
                             fill=(250, 215, 140) if lit else rgb255(c * rng.uniform(0.2, 0.7)))
        x += bw + rng.uniform(-5, 60)
    ground = h - rng.uniform(0, 0.2) * h
    dr.rectangle((0, ground, w, h), fill=rgb255(colour(rng, 0.2, 0.5) * (0.15 if kind == "night" else 1)))
    return im.filter(ImageFilter.GaussianBlur(rng.uniform(0, 2)))


def scribble(rng, dr, x, y, size, ink, width):
    """One handwritten word: a wavy line."""
    n = int(rng.integers(8, 40))
    xs = x + np.arange(n) * size * 0.28 + rng.normal(0, size * 0.12, n)
    ys = y + rng.uniform(-0.5, 0.5, n) * size * rng.choice([1, 1, 1.8], n)
    dr.line(list(zip(xs, ys, strict=True)), fill=ink, width=width, joint="curve")
    return xs[-1]


def written(rng, w, h, paper=False):
    """A whiteboard (or a sheet of paper) with writing and drawings, 500 px per metre."""
    w, h = max(32, int(500 * w)), max(32, int(500 * h))
    base = colour(rng, 0.82, 0.99, 0.03)
    a = base * (0.97 + 0.04 * noise(rng, h, w, 4)[..., None])
    im = to_image(a)
    if not paper and rng.random() < 0.6:                                # badly wiped earlier writing
        old = im.copy()
        dr = ImageDraw.Draw(old)
        for _ in range(rng.integers(2, 12)):
            scribble(rng, dr, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(10, 40), rgb255(colour(rng, 0.3, 0.7, 0.5)), 6)
        im = Image.blend(im, old.filter(ImageFilter.GaussianBlur(rng.uniform(3, 9))), rng.uniform(0.1, 0.5))
    dr = ImageDraw.Draw(im)
    if rng.random() < (0.05 if paper else 0.2):                         # printed grid
        p, c = int(pick(rng, 15, 25, 50)), rgb255(base * 0.88)
        for x in range(0, w, p): dr.line((x, 0, x, h), fill=c)
        for y in range(0, h, p): dr.line((0, y, w, y), fill=c)
    if not paper and rng.random() < 0.3:                                # clean board
        return im
    inks = [(20, 20, 25), (20, 40, 160), (190, 25, 30), (15, 120, 50)]
    for _ in range(rng.integers(1, 6)):                                 # blocks of text and boxes with arrows
        x0, y, ink = rng.uniform(0, 0.8 * w), rng.uniform(0, 0.9 * h), pick(rng, *inks)
        size, width = rng.uniform(5, 14) if paper else rng.uniform(8, 32), int(rng.integers(1, 5))
        if rng.random() < 0.7:
            for _ in range(rng.integers(1, 7)):
                x = x0
                for _ in range(rng.integers(1, 5)):
                    x = scribble(rng, dr, x, y, size, ink, width) + size
                y += size * 2.2
        else:
            for _ in range(rng.integers(1, 5)):
                x, y, bw, bh = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(20, 0.35 * w + 20), rng.uniform(15, 0.35 * h + 15)
                (dr.rectangle if rng.random() < 0.6 else dr.ellipse)((x, y, x + bw, y + bh), outline=ink, width=width)
                dr.line((x + bw, y + bh / 2, x + bw * 1.6, y + bh * rng.uniform(-1, 2)), fill=ink, width=width)
    return im


def artwork(rng, w, h):
    """A photo, painting or printed poster: never a white sheet, in a frame that would be a whiteboard."""
    im = outside(rng, pick(rng, "sky", "town", "garden", "garden", "night")) if rng.random() < 0.5 else to_image(fractal(rng, 256, 256, 4)[..., None] * colour(rng, 0.4, 1.3, 0.9))
    im = im.resize((max(32, int(500 * w)), max(32, int(500 * h))))
    dr = ImageDraw.Draw(im)
    for _ in range(rng.integers(0, 4)):
        x, y = rng.uniform(0, im.width), rng.uniform(0, im.height)
        dr.rectangle((x, y, x + rng.uniform(20, im.width), y + rng.uniform(8, 60)), fill=rgb255(colour(rng, 0, 1, 0.8)))
    return im


def folds(rng, vertical=True):
    """Curtain (vertical folds) or blind (horizontal slats)."""
    n = 256
    s = np.sin(np.linspace(0, math.pi * rng.uniform(16, 50), n) + 2 * noise(rng, 1, n, 6)[0]) * rng.uniform(0.05, 0.3)
    a = np.ones((n, n, 1)) * colour(rng, 0.3, 1.0, 0.3) * (0.9 + (s[None, :] if vertical else s[:, None])[..., None])
    return to_image(a)


# --------------------------------------------------------------------------------------
# Random rooms
# --------------------------------------------------------------------------------------
# geom axes of every box: local x = world x, local y = world z (up), local z = towards the room; 2D textures lie in local xy
BOX_QUAT = generate.R2quat(np.column_stack([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]))
WHITE = np.array([0.93, 0.93, 0.92])
HALF = 4.0                              # the wall reaches from x = -HALF to HALF


class Room:
    """Builds the MjSpec of one random room; `targets` are the outer rectangles (x0, z0, x1, z1) of windows and boards."""

    def __init__(self, rng):
        self.rng, self.spec, self.used, self.holes, self.targets, self.count = rng, mujoco.MjSpec(), [], [], [], 0
        self.world = self.spec.worldbody

    def material(self, image, emission=0.0, repeat=1):
        self.count += 1
        name = f"m{self.count}"
        a = np.asarray(image.convert("RGB"))
        t = self.spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=a.shape[1], height=a.shape[0], nchannel=3)
        t.data = a.tobytes()
        m = self.spec.add_material(name=name, emission=emission, specular=0.1, texrepeat=[repeat, repeat])
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
        return name

    def box(self, name, lo, hi, look, alpha=1.0, emission=0.0):
        """Box between the corners lo and hi (world x, y, z); look = RGB in 0..1 or an image for its front."""
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        s = np.maximum((hi - lo) / 2, 5e-4)
        kw = dict(material=self.material(look, emission)) if isinstance(look, Image.Image) else dict(rgba=[*np.clip(look, 0, 1), alpha])
        self.count += 1
        self.world.add_geom(name=f"{name}_{self.count}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(lo + hi) / 2, size=[s[0], s[2], s[1]],
                            quat=BOX_QUAT, contype=0, conaffinity=0, **kw)

    def border(self, name, rect, width, front, back, look):
        """Four bars inside the rectangle."""
        x0, z0, x1, z1 = rect
        for a, b, c, d in ((x0, z1 - width, x1, z1), (x0, z0, x1, z0 + width), (x0, z0 + width, x0 + width, z1 - width),
                           (x1 - width, z0 + width, x1, z1 - width)):
            self.box(name, (a, front, b), (c, back, d), look)
        return x0 + width, z0 + width, x1 - width, z1 - width

    # ---- the things to find ----
    def window(self, rect):
        rng = self.rng
        self.holes.append(rect)
        self.targets.append(rect)
        look = WHITE * rng.uniform(0.85, 1.05)
        if rng.random() < 0.45:
            look = pick(rng, colour(rng, 0.12, 0.3, 0.1), colour(rng, 0.03, 0.12, 0.1), np.array((0.4, 0.25, 0.14)) * rng.uniform(0.6, 1.7),
                        colour(rng, 0.45, 0.75, 0.05), colour(rng, 0.2, 0.9, 0.6))
        width = min(rng.uniform(0.03, 0.10), 0.12 * min(rect[2] - rect[0], rect[3] - rect[1]))
        lip = rng.uniform(0.004, 0.045)                                 # frame in front of the glass
        front = rng.uniform(-0.03, 0.0) if rng.random() < 0.3 else rng.uniform(0.0, 0.17)
        glass, back = front + lip, front + lip + rng.uniform(0.02, 0.05)
        x0, z0, x1, z1 = self.border("frame_outer", rect, width, front, back, look)
        cols = 1 + (x1 - x0 > rng.uniform(0.6, 1.4)) + (x1 - x0 > rng.uniform(1.2, 2.2))
        rows = 1 + (z1 - z0 > 0.8 and rng.random() < 0.2)
        post, split = width * rng.uniform(0.5, 1.2), rng.uniform(0.55, 0.8)
        xs = np.linspace(x0, x1 + post, cols + 1)
        zs = [z0, z1 + post] if rows == 1 else [z0, z0 + split * (z1 - z0), z1 + post]
        for x in xs[1:-1]: self.box("frame_post", (x - post, front, z0), (x, back, z1), look)
        for z in zs[1:-1]: self.box("frame_post", (x0, front, z - post), (x1, back, z), look)
        sash, bars = rng.random() < 0.6, rng.random() < 0.2
        sash_w, step, tint = rng.uniform(0.02, 0.06), rng.uniform(0.004, 0.02), colour(rng, 0.7, 1.0, 0.08)
        nx, nz, bar = rng.integers(1, 4), rng.integers(1, 5), rng.uniform(0.012, 0.03)
        alpha = rng.uniform(0.02, 0.25)
        for a, b in zip(xs[:-1], xs[1:] - post, strict=True):
            for c, d in zip(zs[:-1], np.array(zs[1:]) - post, strict=True):
                pane = (a, c, b, d)
                if sash and min(b - a, d - c) > 5 * sash_w:
                    pane = self.border("frame_sash", pane, sash_w, front - step, back, look)
                    if rng.random() < 0.7:                              # handle: a base plate and a lever
                        hx = pick(rng, a, b - sash_w) + sash_w / 2
                        hz, metal = (c + d) / 2, pick(rng, look, colour(rng, 0.6, 0.9, 0.03), np.full(3, 0.1))
                        self.box("frame_handle", (hx - 0.012, front - step - 0.012, hz - 0.03), (hx + 0.012, front, hz + 0.03), metal)
                        dx, dz = pick(rng, (0.0, -0.12), (0.0, -0.12), (0.12 if hx < (a + b) / 2 else -0.12, 0.0))
                        self.box("frame_handle", (hx - 0.009 * (dx == 0), front - step - 0.05, hz - 0.009 * (dz == 0)),
                                 (hx + dx + 0.009 * (dx == 0), front - step - 0.03, hz + dz + 0.009 * (dz == 0)), metal)
                p0, q0, p1, q1 = pane
                self.box("glass", (p0, glass, q0), (p1, glass + 0.006, q1), tint, alpha=alpha)
                if bars:                                                # muntins: thin bars on the glass
                    for x in np.linspace(p0, p1, nx + 1)[1:-1]:
                        self.box("frame_muntin", (x - bar / 2, glass - 0.008, q0), (x + bar / 2, glass + 0.012, q1), look)
                    for z in np.linspace(q0, q1, nz + 1)[1:-1]:
                        self.box("frame_muntin", (p0, glass - 0.008, z - bar / 2), (p1, glass + 0.012, z + bar / 2), look)
        if rng.random() < 0.75:                                         # sill, sometimes with things on it
            out, over, th = rng.uniform(0.02, 0.25), rng.uniform(0, 0.06), rng.uniform(0.015, 0.04)
            sill = pick(rng, WHITE, look, colour(rng, 0.3, 0.9, 0.1))
            self.box("sill", (rect[0] - over, -out, rect[1] - th), (rect[2] + over, front + 0.01, rect[1]), sill)
            for _ in range(rng.integers(1, 4) if rng.random() < 0.3 else 0):
                x, s, zt = rng.uniform(rect[0], rect[2]), rng.uniform(0.03, 0.09), rng.uniform(0.06, 0.3)
                self.box("thing", (x - s, -out * 0.9, rect[1]), (x + s, -out * 0.9 + min(2 * s, out), rect[1] + zt), colour(rng, 0.1, 0.9, 0.8))
        u = rng.random()
        if u < 0.10:                                                    # curtains
            cloth = folds(rng)
            for side in ([0], [1], [0, 1])[rng.integers(3)]:
                w = rng.uniform(0.15, 0.45) * (rect[2] - rect[0])
                x = rect[0] - 0.15 if side == 0 else rect[2] + 0.15 - w
                self.box("curtain", (x, -0.33, 0.02 if rng.random() < 0.6 else rect[1] - 0.1), (x + w, -0.28, rect[3] + 0.15), cloth)
        elif u < 0.17:                                                  # blind, partly down
            down = rng.uniform(0.1, 0.6) * (rect[3] - rect[1])
            self.box("blind", (rect[0] + 0.01, front - 0.06, rect[3] - down), (rect[2] - 0.01, front - 0.055, rect[3]), folds(rng, False))

    def board(self, rect):
        rng = self.rng
        self.targets.append(rect)
        look = colour(rng, 0.6, 0.85, 0.03) if rng.random() < 0.65 else pick(rng, WHITE, np.full(3, 0.08), colour(rng, 0.2, 0.8, 0.8))
        depth, width = rng.uniform(0.008, 0.03), rng.uniform(0.008, 0.035)
        x0, z0, x1, z1 = self.border("board_frame", rect, width, -depth, 0.01, look)
        y = -depth * rng.uniform(0.4, 0.9)
        self.box("board_surface", (x0, y, z0), (x1, 0.0, z1), written(rng, x1 - x0, z1 - z0))
        if rng.random() < 0.5:                                          # plastic corners
            c, s = pick(rng, np.full(3, 0.15), np.full(3, 0.5), WHITE), width * rng.uniform(1.1, 2)
            for x in (rect[0] - 0.002, rect[2] + 0.002 - s):
                for z in (rect[1] - 0.002, rect[3] + 0.002 - s):
                    self.box("board_frame_corner", (x, -depth - 0.003, z), (x + s, 0.0, z + s), c)
        if rng.random() < 0.65:                                         # tray with pens and an eraser
            mid, half, out = (x0 + x1) / 2, (x1 - x0) / 2 * pick(rng, 1.0, 0.7, 0.35), rng.uniform(0.04, 0.08)
            top = rect[1] + rng.uniform(0.0, 0.01)
            self.box("board_frame_tray", (mid - half, -depth - out, top - 0.012), (mid + half, 0.0, top), look)
            for _ in range(rng.integers(0, 6)):
                x, size = rng.uniform(mid - half, mid + half - 0.05), pick(rng, (0.13, 0.017), (0.13, 0.017), (0.12, 0.045))
                self.box("pen", (x, -depth - out + 0.01, top), (x + size[0], -depth - out + 0.03, top + size[1]), colour(rng, 0.1, 0.9, 0.9))
        for _ in range(rng.integers(1, 9) if rng.random() < 0.4 else 0):    # magnets, some holding a sheet of paper
            x, z, s, c = rng.uniform(x0 + 0.02, x1 - 0.02), rng.uniform(z0 + 0.02, z1 - 0.02), rng.uniform(0.008, 0.018), colour(rng, 0.1, 0.9, 0.9)
            w, h = pick(rng, (0.21, 0.297), (0.297, 0.21), (0.076, 0.076))
            if rng.random() < 0.3 and x0 < x - w / 2 and x + w / 2 < x1 and z - h > z0:
                self.box("board_surface_paper", (x - w / 2, y - 0.001, z - h + 0.02), (x + w / 2, y, z + 0.02), written(rng, w, h, paper=True))
            self.box("board_surface_magnet", (x - s, y - 0.009, z - s), (x + s, y, z + s), c)

    # ---- everything else ----
    def picture(self, rect):
        rng = self.rng
        w = rng.uniform(0.01, 0.06)
        inner = self.border("picture", rect, w, -rng.uniform(0.01, 0.04), 0.0, pick(rng, WHITE, np.full(3, 0.05), wood(rng, 1, 4)[0, 0], colour(rng)))
        self.box("picture", (inner[0], -0.006, inner[1]), (inner[2], 0, inner[3]), artwork(rng, inner[2] - inner[0], inner[3] - inner[1]))

    def sheet(self, rect):
        """Unframed poster, or a sheet of paper with writing (up to A2)."""
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        paper = max(w, h) < 0.6 and self.rng.random() < 0.7
        self.box("poster", (rect[0], -0.002, rect[1]), (rect[2], 0, rect[3]), written(self.rng, w, h, True) if paper else artwork(self.rng, w, h))

    def tv(self, rect):
        rng = self.rng
        x0, z0, x1, z1 = self.border("tv", rect, rng.uniform(0.005, 0.025), -0.06, -0.01, np.full(3, rng.uniform(0.02, 0.12)))
        on = rng.random() < 0.35
        screen = outside(rng) if on else to_image(np.ones((64, 64, 1)) * colour(rng, 0.02, 0.1, 0.1))
        self.box("tv", (x0, -0.057, z0), (x1, -0.01, z1), screen, emission=0.6 if on else 0.0)

    def door(self, rect):
        rng = self.rng
        c = WHITE * rng.uniform(0.8, 1) if rng.random() < 0.5 else colour(rng, 0.15, 0.9, 0.3)
        x0, z0, x1, z1 = rect
        self.border("door", (x0, z0 - 0.1, x1, z1), rng.uniform(0.04, 0.09), -0.03, 0.0, c * rng.uniform(0.8, 1.1))
        self.box("door", (x0, -0.01, z0), (x1, 0, z1), to_image(wood(rng, 256, 128)) if rng.random() < 0.4 else c)
        for a, b in (((0.2, 0.45), (0.55, 0.9)) if rng.random() < 0.5 else ()):    # raised panels
            h = z1 - z0
            self.border("door", (x0 + 0.15, z0 + a * h, x1 - 0.15, z0 + b * h), 0.02, -0.018, 0, c * 0.93)
        hx = pick(rng, x0 + 0.12, x1 - 0.12)
        self.box("door", (hx - 0.06, -0.07, 1.04), (hx + 0.06, -0.05, 1.06), colour(rng, 0.4, 0.9, 0.05))

    def cupboard(self, rect):
        rng = self.rng
        x0, z0, x1, z1 = rect
        depth, n = rng.uniform(0.15, 0.4), int(rng.integers(1, 4))
        c = to_image(wood(rng, 256, 256)) if rng.random() < 0.35 else (WHITE if rng.random() < 0.5 else colour(rng, 0.1, 0.9, 0.3))
        self.box("cupboard", (x0, -depth, z0), (x1, 0, z1), colour(rng, 0.1, 0.8, 0.1))
        xs = np.linspace(x0, x1, n + 1)
        for a, b in zip(xs[:-1], xs[1:], strict=True):
            self.box("cupboard", (a + 0.004, -depth - 0.018, z0 + 0.004), (b - 0.004, -depth, z1 - 0.004), c)
            self.box("cupboard", (b - 0.05, -depth - 0.04, (z0 + z1) / 2 - 0.07), (b - 0.035, -depth - 0.018, (z0 + z1) / 2 + 0.07), np.full(3, 0.5))

    def place(self, add, w, h, bottom, near=0.0):
        """Add a w x h thing at a free place, as close to x = near as possible."""
        for k in range(12):
            x = near + (self.rng.uniform(-0.15, 0.15) if k == 0 else self.rng.uniform(-0.35, 0.35) * k)
            r = (x - w / 2, bottom, x + w / 2, bottom + h)
            if max(-r[0], r[2]) < HALF - 0.1 and all(r[2] + 0.06 < u[0] or r[0] - 0.06 > u[2] or r[3] + 0.06 < u[1] or r[1] - 0.06 > u[3] for u in self.used):
                self.used.append(r)
                add(r)
                return r
        return None

    def wall(self, image, half=HALF, top=2.9, thickness=0.28):
        """The wall with a hole for every window: a mesh, so the texture runs on across the pieces and lights fall off smoothly."""
        vert, uv, face = [], [], []

        def quad(p, uvs):                                               # corners counter-clockwise as seen from the room
            face.extend([[len(vert), len(vert) + 1, len(vert) + 2], [len(vert), len(vert) + 2, len(vert) + 3]])
            vert.extend(p); uv.extend(uvs)

        xs = np.unique([*np.linspace(-half, half, 21), *(h[k] for h in self.holes for k in (0, 2))])
        zs = np.unique([*np.linspace(0, top, 9), *(h[k] for h in self.holes for k in (1, 3))])
        for a, b in zip(xs[:-1], xs[1:], strict=True):
            for c, d in zip(zs[:-1], zs[1:], strict=True):
                if not any(h[0] < (a + b) / 2 < h[2] and h[1] < (c + d) / 2 < h[3] for h in self.holes):
                    quad([(a, 0, c), (b, 0, c), (b, 0, d), (a, 0, d)], [(x / 2, z / 2) for x, z in ((a, c), (b, c), (b, d), (a, d))])
        t = thickness
        for x0, z0, x1, z1 in self.holes:
            for p, q in (((x0, z0), (x1, z0)), ((x1, z0), (x1, z1)), ((x1, z1), (x0, z1)), ((x0, z1), (x0, z0))):
                s = 0.5 * max(abs(q[0] - p[0]), abs(q[1] - p[1]))
                quad([(p[0], 0, p[1]), (q[0], 0, q[1]), (q[0], t, q[1]), (p[0], t, p[1])], [(0, 0), (s, 0), (s, t / 2), (0, t / 2)])
        self.spec.add_mesh(name="wall", uservert=np.ravel(vert), usertexcoord=np.ravel(uv), userface=np.ravel(face),
                           inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        self.world.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="wall", material=self.material(image), contype=0, conaffinity=0)


def random_room(rng, kind):
    """kind: window | board | both | none -> Room with everything but the camera."""
    room = Room(rng)
    extra = []
    if kind in ("window", "both"):
        w, h, z = rng.uniform(0.5, 1.8), rng.uniform(0.6, 1.8), rng.uniform(0.55, 1.15)
        room.place(room.window, w, min(h, 2.6 - z), z)
        if rng.random() < 0.2:
            extra.append((room.window, w, min(h, 2.6 - z), z, w * 1.2))
    if kind in ("board", "both"):
        w, h = rng.uniform(0.4, 2.0), rng.uniform(0.3, 1.2)
        room.place(room.board, w, h, rng.uniform(1.0, 1.7) - h / 2 + 0.1, 1.2 if kind == "both" else 0.0)
    for _ in range(rng.integers(3, 8) if kind == "none" else rng.integers(0, 7)):
        side, u = rng.choice([-1, 1]) * rng.uniform(0.0 if kind == "none" else 0.6, 2.2), rng.random()
        if u < 0.35: extra.append((room.picture, rng.uniform(0.2, 1.1), rng.uniform(0.2, 0.9), rng.uniform(0.9, 1.6), side))
        elif u < 0.6: extra.append((room.sheet, rng.uniform(0.15, 0.9), rng.uniform(0.2, 0.9), rng.uniform(0.9, 1.6), side))
        elif u < 0.72: extra.append((room.tv, (w := rng.uniform(0.7, 1.5)), w * 0.57, rng.uniform(0.8, 1.4), side))
        elif u < 0.84: extra.append((room.door, rng.uniform(0.7, 1.0), rng.uniform(1.95, 2.2), 0.0, side))
        elif u < 0.93: extra.append((room.cupboard, rng.uniform(0.4, 1.4), rng.uniform(0.7, 2.0), 0.0, side))
        else: extra.append((room.cupboard, rng.uniform(0.4, 1.4), rng.uniform(0.4, 0.8), rng.uniform(1.4, 1.8), side))
    for e in extra:
        room.place(*e)

    room.wall(wall_texture(rng))
    if room.holes:                                                      # daylight or another room behind the windows
        y, half = rng.uniform(0.8, 6.0), 7.0
        room.box("behind", (-half, y, -2.2), (half, y + 0.01, 4.5), outside(rng), emission=rng.uniform(0.5, 1.0))
    floor = to_image(wood(rng, 512, 512)) if rng.random() < 0.5 else to_image(np.ones((64, 64, 1)) * colour(rng, 0.15, 0.8, 0.15))
    room.world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[HALF, 4, 0.1], pos=[0, -3, 0], material=room.material(floor, repeat=4))
    room.box("ceiling", (-HALF, -6, 2.9), (HALF, 0, 2.95), WHITE)
    sides, c = [-HALF, HALF], colour(rng, 0.4, 0.95, 0.1)
    if rng.random() < 0.4:                                              # a corner of the room close by
        x = rng.choice([-1, 1]) * rng.uniform(1.3, 3.5)
        if all(not u[0] - 0.4 < x < u[2] + 0.4 for u in room.used):
            sides.append(x)
    for x in sides:
        room.box("side_wall", (x, -6, 0), (x + math.copysign(0.1, x), 0, 2.9), c)

    head = room.spec.visual.headlight
    head.ambient, head.diffuse, head.specular = [rng.uniform(0.15, 0.45)] * 3, [rng.uniform(0.0, 0.3)] * 3, [0.05] * 3
    n = int(rng.integers(1, 4))
    for i in range(n):
        warm = np.array((1, rng.uniform(0.85, 1.0), rng.uniform(0.65, 1.0)))
        pos = np.array((rng.uniform(-2.5, 2.5), rng.uniform(-3.5, -0.6), rng.uniform(1.8, 2.8)))
        room.world.add_light(pos=pos, dir=np.array((rng.uniform(-1, 1), 0, rng.uniform(0.8, 1.6))) - pos, diffuse=warm * rng.uniform(0.3, 0.9) / math.sqrt(n),
                             specular=[0.2] * 3, castshadow=i == 0, cutoff=80, exponent=rng.uniform(0, 3))
    room.spec.visual.quality.shadowsize = 1024
    room.spec.visual.map.znear = 0.005
    return room


def aim(rng, room):
    """Random D435i pose looking at an edge or the inside of a target -> position, rotation (columns: camera x right, y up, z back)
    and the numbers for index.csv."""
    rects = room.targets or room.used or [(-0.5, 1.0, 0.5, 1.6)]
    x0, z0, x1, z1 = rects[rng.integers(len(rects))]
    u = rng.random(2)
    if rng.random() < 0.6:
        u[rng.integers(2)] = rng.integers(2)                            # on the border: the usual picture shows only a part
    dist, yaw, pitch = rng.uniform(0.4, 2.5), rng.normal(0, 0.3), rng.normal(0.05, 0.22)
    roll = rng.normal(0, 0.08) if rng.random() < 0.9 else rng.uniform(-0.8, 0.8)    # the camera turns with joint 7
    look = np.array((x0 + u[0] * (x1 - x0), 0.0, z0 + u[1] * (z1 - z0)))
    yaw, pitch = np.clip(yaw, -0.8, 0.8), np.clip(pitch, -0.6, 0.6)
    back = np.array((math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)))
    pos = look + back * dist / (math.cos(yaw) * math.cos(pitch))        # dist = distance to the wall
    if pos[2] < 0.3 or pos[2] > 2.3:
        return aim(rng, room)
    right = np.cross((0, 0, 1), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    c, s = math.cos(roll), math.sin(roll)
    return pos, np.column_stack([c * right + s * up, c * up - s * right, back]), dict(
        distance_m=round(dist, 2), yaw_deg=round(math.degrees(yaw)), pitch_deg=round(math.degrees(pitch)), roll_deg=round(math.degrees(roll)))


def add_tool(rng, room, pos, R):
    """The squeegee tool in front of the camera, as it is mounted on the flange. Returns False if it would reach the wall."""
    p_cam, R_cam = generate.camera_pose()                               # camera_link (x forward, y left, z up) in the flange frame
    R_f = R @ np.column_stack([[0, 0, -1.0], [-1.0, 0, 0], [0, 1.0, 0]]) @ R_cam.T
    p_f = pos - R_f @ (p_cam + rng.normal(0, 0.004, 3))
    T = generate.tool_geometry()
    if (p_f + R_f @ T["tcp"][0])[1] > -0.03:
        return False
    tint = colour(rng, 0.2, 0.95, 0.9) if rng.random() < 0.4 else None  # printed in whatever colour is at hand
    for name, p, Rv, rgba in T["visuals"]:
        room.spec.add_mesh(name=name, file=os.path.join(generate.MESH_TOOL, generate.TOOL_MESHES[name]), scale=[generate.TOOL["scale"]] * 3)
        room.world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=p_f + R_f @ p, quat=generate.R2quat(R_f @ Rv),
                            rgba=[*(rgba[:3] if tint is None else tint), 1], contype=0, conaffinity=0)
    for name, _, size, p, Rv, part in T["cols"]:
        if part == "blade":
            room.world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=np.array(size) / 2, pos=p_f + R_f @ p, quat=generate.R2quat(R_f @ Rv),
                                rgba=[0.1, 0.1, 0.12, 1] if name == "rubber" else [0.75, 0.75, 0.78, 1], contype=0, conaffinity=0)
    return True


def photo_effects(rng, rgb, label):
    """What the renderer leaves out: reflections on glass and board, exposure, white balance, lens blur, sensor noise."""
    h, w = label.shape
    a = rgb.astype(np.float32) / 255
    mirrored = outside(rng, "room" if rng.random() < 0.6 else None)     # seen from outside a window mirrors sky and houses
    room = np.asarray(mirrored.resize((w, h)).filter(ImageFilter.GaussianBlur(rng.uniform(2, 12))), np.float32) / 255
    y, x = np.mgrid[:h, :w].astype(np.float32)
    for _ in range(rng.integers(0, 3)):                                 # lamps and bright windows behind the camera
        cx, cy, sx, sy, p = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(8, 70), rng.uniform(8, 70), pick(rng, 2, 6)
        room = room + rng.uniform(0.4, 1.2) * np.exp(-np.abs((x - cx) / sx) ** p - np.abs((y - cy) / sy) ** p)[..., None]
    for cls, most in ((WINDOW_GLASS, 0.7), (BOARD_SURFACE, 0.3)):
        k = rng.uniform(0, most) if rng.random() < 0.7 else 0.0
        m = (label == cls)[..., None] * k * (0.5 + 0.5 * noise(rng, h, w, 3)[..., None])
        a = a * (1 - 0.5 * m) + m * room
    a = a * np.clip(rng.uniform(0.3, 0.62) / a.mean(), 0.6, 2.5) * rng.uniform(0.92, 1.08, 3)      # auto exposure
    r2 = ((x - w / 2) ** 2 + (y - h / 2) ** 2) / (w * w / 4 + h * h / 4)
    a = np.clip(a * (1 - rng.uniform(0, 0.3) * r2)[..., None], 0, 1) ** rng.uniform(0.75, 1.25)
    a = np.asarray(to_image(a).filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.1))), np.float32) / 255
    a = a + rng.normal(0, rng.uniform(0.002, 0.03), a.shape)
    return np.asarray(to_image(a))


def make_example(seed):
    """Picture number `seed` -> rgb, depth, label, dict of its index.csv row. Needs a process of its own (one renderer each)."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(["window", "board", "both", "none"], p=[0.48, 0.32, 0.10, 0.10])
    room = random_room(rng, kind)
    pos, R, view = aim(rng, room)
    tool = rng.random() < 0.6 and add_tool(rng, room, pos, R)
    room.world.add_camera(name="colour", pos=pos, quat=generate.R2quat(R))
    model = room.spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rgb, depth, label = render_rgbd(model, data, "colour")
    return photo_effects(rng, rgb, label), depth, label, dict(kind=str(kind), tool=int(tool), **view, **shares(label))


def shares(label):
    return dict(window=round(float(np.isin(label, (WINDOW_FRAME, WINDOW_GLASS)).mean()), 4),
                board=round(float(np.isin(label, (BOARD_FRAME, BOARD_SURFACE)).mean()), 4))


def make_arm_example(seed):
    """The same from the camera on the arm in a random make_scene: close, rolled, the tool in view, as sim_camera shows it.

    Half of the pictures have the plain look of the simulation, the others random colours, light and photo effects.
    """
    rng = np.random.default_rng([seed, 1])
    kind = pick(rng, "window", "board")
    with tempfile.TemporaryDirectory() as folder:
        model = mujoco.MjModel.from_xml_path(make_scene(
            folder, kind, distance=rng.uniform(0.55, 0.95), width=rng.uniform(0.45, 1.3), height=rng.uniform(0.45, 1.3),
            center_height=rng.uniform(0.3, 0.6), offset_y=rng.uniform(-0.15, 0.15), yaw_deg=rng.uniform(-15, 15),
            tilt_deg=rng.uniform(-5, 5)).mjcf)
    plain = rng.random() < 0.5
    if not plain:
        frame, wall = colour(rng, 0.1, 1.0), colour(rng, 0.2, 0.95)
        for i in range(model.ngeom):
            name = model.geom(i).name
            if name.startswith(("frame_", "board_frame")):
                model.geom_rgba[i, :3] = frame
            elif name in ("wall", "sill", "stand"):
                model.geom_rgba[i, :3] = wall if name == "wall" else colour(rng, 0.2, 1.0)
            elif name == "glass":
                model.geom_rgba[i] = (*colour(rng, 0.8, 1.0, 0.05), 1) if kind == "board" else (*colour(rng, 0.4, 1.0), rng.uniform(0.03, 0.4))
        model.mat_rgba[model.material("grid").id, :3] = rng.uniform(0.3, 3.0, 3)
        model.light_dir[0] = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, -0.3)
        model.vis.headlight.diffuse[:] = rng.uniform(0.2, 0.8)
        model.vis.headlight.ambient[:] = rng.uniform(0.1, 0.5)
    data = mujoco.MjData(model)
    label = np.zeros(1)
    while (label > 0).mean() < 0.15 or np.isin(label, (WINDOW_FRAME, BOARD_FRAME)).mean() < 0.01:       # without an edge it could be a wall
        data.qpos[:7] = HOME_Q + rng.uniform(-1, 1, 7) * (0.4, 0.3, 0.4, 0.3, 0.5, 0.4, 3.1)
        mujoco.mj_forward(model, data)
        rgb, depth, label = render_rgbd(model, data, "depth_camera")
    return rgb if plain else photo_effects(rng, rgb, label), depth, label, dict(kind=kind, plain=int(plain), **shares(label))


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
FIRST_SEED = dict(train=0, val=1_000_000, test=2_000_000)


def write_example(job):
    seed, folder, make = job
    rgb, _, label, row = make(seed)
    name = f"{seed:07d}"
    buf = io.BytesIO()                                                  # JPEG artefacts of different strength
    Image.fromarray(rgb).save(buf, "JPEG", quality=70 + seed % 26)
    (folder / "images" / f"{name}.jpg").write_bytes(buf.getvalue())
    Image.fromarray(label).save(folder / "labels" / f"{name}.png")
    return dict(name=name, **row)


def write_split(folder, split, n, workers, make):
    for d in ("images", "labels"):
        (folder / d).mkdir(parents=True, exist_ok=True)
    index = folder / "index.csv"
    done = {r["name"] for r in csv.DictReader(index.open())} if index.exists() else set()
    first = FIRST_SEED[split]
    jobs = [(s, folder, make) for s in range(first, first + n) if f"{s:07d}" not in done]
    # a new process for every picture: one renderer each
    with multiprocessing.get_context("fork").Pool(workers, maxtasksperchild=1) as pool, index.open("a", newline="") as f:
        for i, row in enumerate(pool.imap(write_example, jobs, chunksize=1)):
            if i == 0 and not done:
                csv.DictWriter(f, row).writeheader()
            csv.DictWriter(f, row).writerow(row)
            f.flush()
            if (i + 1) % 100 == 0:
                print(f"{split}: {len(done) + i + 1} / {n}", flush=True)


def contact_sheet(folder, path, columns=6, rows=5):
    """Pictures spread over the split, each above the same picture with its classes painted over it."""
    names = sorted(p.stem for p in (folder / "images").glob("*.jpg"))
    names = [names[i] for i in np.linspace(0, len(names) - 1, min(len(names), columns * rows)).astype(int)]
    w, h = WIDTH // 2, HEIGHT // 2
    sheet = Image.new("RGB", (columns * w, rows * 2 * h + rows * 6), "white")
    for i, n in enumerate(names):
        rgb = np.asarray(Image.open(folder / "images" / f"{n}.jpg"))
        label = np.asarray(Image.open(folder / "labels" / f"{n}.png"))
        x, y = i % columns * w, i // columns * (2 * h + 6)
        sheet.paste(Image.fromarray(rgb).resize((w - 4, h)), (x, y))
        sheet.paste(Image.fromarray(overlay(rgb, label, 0.6)).resize((w - 4, h)), (x, y + h))
    sheet.save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=FIRST_SEED, required=True)
    ap.add_argument("--n", type=int, default=300, help="pictures in the split")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--arm", action="store_true", help="pictures of the camera on the simulated arm instead of rooms")
    ap.add_argument("--out", type=Path, help="default: data/cv/synth, with --arm data/cv/arm")
    ap.add_argument("--sheet", help="only write a contact sheet of the split to this file")
    args = ap.parse_args()
    out = (args.out or ROOT / "data" / "cv" / ("arm" if args.arm else "synth")) / args.split
    if args.sheet:
        contact_sheet(out, args.sheet)
    else:
        write_split(out, args.split, args.n, args.workers, make_arm_example if args.arm else make_example)

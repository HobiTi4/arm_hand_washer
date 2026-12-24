#!/usr/bin/env python3
"""How good the segmentation model is, on the synthetic, the simulated arm's, the robot camera's and the real pictures of data/cv.

    python cv/evaluate.py --model surface_seg.onnx                       # tables for the test pictures (needs onnxruntime, no GPU)
    python cv/evaluate.py --model surface_seg.onnx --sheet /tmp/sheets   # and pictures of the real test photos, worst first

Every picture is cut to the camera's 16:9 and measured at three rolls: upright, 63 deg (home_q) and 180 deg (wiping pose), and once
more "close", as from the arm's working distance: the window or board is about as large as the view and only a corner of it is
seen. Real photos do not tell the frame from the surface, so there only "window" and "board" are measured. The pictures of the robot's
camera (data/cv/robot, private, left out if they are not there) are measured for every place on its own.
"""
import argparse, csv, html, time
from pathlib import Path

import numpy as np
from classes import BOARD, HEIGHT, IGNORE, NAMES, WIDTH, WINDOW, WINDOW_FRAME, overlay, preprocess
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
VIEWS = {"0 deg": (0, False), "63 deg": (63, False), "180 deg": (180, False), "close, 63 deg": (63, True)}      # roll, close
ARM_VIEWS = {"as seen": (0, False), "180 deg": (180, False)}        # the arm's camera is close and rolled already
ROBOT_VIEWS = {"as seen": (0, False), "63 deg": (63, False), "180 deg": (180, False), "270 deg": (270, False)}
FILL = (124, 116, 104)                              # empty corners of a rolled picture: the ImageNet mean, 0 after normalisation
MIN_SHARE = 0.03                                    # a window / board is "seen" when it covers this share of the picture
KINDS = ("background", "window", "board")
TO_KIND = np.zeros(256, np.int64)                   # label or model class -> index in KINDS
TO_KIND[[1, 2, WINDOW]], TO_KIND[[3, 4, BOARD]] = 1, 2


def available(data, source):
    return (Path(data) / source / "test" / "index.csv").exists()


def load(data, source, split):
    """Rows of index.csv with the paths of the picture ("image") and its label image ("label")."""
    folder = Path(data) / source / split
    with open(folder / "index.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        name = r["image_id"] if "image_id" in r else r["name"]          # real / rendered
        r.update(id=name, source=source, image=folder / "images" / f"{name}.jpg", label=folder / "labels" / f"{name}.png")
    return rows


def target_box(label):
    """x0, y0, x1, y1 around everything that is a window or a board; the whole picture if there is none."""
    target = TO_KIND[np.asarray(label)] > 0
    if not target.any():
        return 0, 0, target.shape[1], target.shape[0]
    x, y = np.nonzero(target.any(0))[0], np.nonzero(target.any(1))[0]
    return int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1


def view(image, label, roll_deg=0, corner=None):
    """The largest 16:9 middle part of a picture (PIL images), turned about its centre -> rgb, label arrays of the model's size.

    With corner = 0..3 the view is as wide as the window or board (at most 4 x zoom) and looks at that quarter of it.
    What lies outside the picture is IGNORE.
    """
    scale, x, y = max(WIDTH / image.width, HEIGHT / image.height), image.width / 2, image.height / 2
    if corner is not None:
        x0, y0, x1, y1 = target_box(label)
        scale = min(4 * scale, max(scale, WIDTH / np.sqrt((x1 - x0) * (y1 - y0))))
        x, y = x0 + (x1 - x0) * (0.25 + 0.5 * (corner % 2)), y0 + (y1 - y0) * (0.25 + 0.5 * (corner // 2))
    size = round(image.width * scale), round(image.height * scale)
    c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
    # output -> input, (WIDTH / 2, HEIGHT / 2) looks at (x, y); PIL takes pixel k at k + 0.5
    m = (c, -s, x * scale - c * WIDTH / 2 + s * HEIGHT / 2, s, c, y * scale - s * WIDTH / 2 - c * HEIGHT / 2)
    rgb = image.convert("RGB").resize(size, Image.BILINEAR).transform((WIDTH, HEIGHT), Image.AFFINE, m, Image.BILINEAR, fillcolor=FILL)
    lab = label.resize(size, Image.NEAREST).transform((WIDTH, HEIGHT), Image.AFFINE, m, Image.NEAREST, fillcolor=IGNORE)
    return np.asarray(rgb), np.asarray(lab)


def confusion(label, predicted, n):
    """n x n pixel counts, rows = truth, columns = prediction; ignored pixels are left out."""
    valid = label != IGNORE
    return np.bincount(label[valid].astype(np.int64) * n + predicted[valid], minlength=n * n).reshape(n, n)


def kind_confusion(label, predicted):
    """The same for background / window / board, whatever the labels say about frame and surface."""
    return confusion(np.where(label == IGNORE, IGNORE, TO_KIND[label]), TO_KIND[predicted], 3)


def iou(c):
    """Intersection over union of every class of a confusion matrix; NaN for a class that is neither there nor predicted."""
    union = c.sum(0) + c.sum(1) - np.diag(c)
    return np.where(union > 0, np.diag(c) / np.maximum(union, 1), np.nan)


def measure(predict, rows, views):
    """Runs predict(rgb) -> class image over the pictures; views[i] = roll, close of picture i. Close views take turns with the corners.

    -> the 5 x 5 confusion (None for "real", whose labels are not that exact) and one dict per picture: id, kind, view, confusion
    (3 x 3), exact (its own 5 x 5).
    """
    pictures = []
    for n, (r, (roll, close)) in enumerate(zip(rows, views, strict=True)):
        seen = roll, n % 4 if close else None
        rgb, label = view(Image.open(r["image"]), Image.open(r["label"]), *seen)
        predicted = predict(rgb)
        exact = None if r["source"] == "real" else confusion(label, predicted, 5)
        pictures.append({"id": r["id"], "kind": r["kind"], "view": seen, "confusion": kind_confusion(label, predicted), "exact": exact, "row": r})
    return (None if exact is None else sum(p["exact"] for p in pictures)), pictures


def mean_iou(c):
    """Mean over the classes that occur in the labels."""
    return iou(c)[c.sum(1) > 0].mean()


def frame_found(c):
    """Whether the window frame of a picture is found: at least half of its pixels, and at least half of what is called frame is frame.

    c: 5 x 5 confusion of the picture. None if no frame is labelled in it.
    """
    right, labelled, called = c[WINDOW_FRAME, WINDOW_FRAME], c[WINDOW_FRAME].sum(), c[:, WINDOW_FRAME].sum()
    return bool(right >= 0.5 * labelled and right >= 0.5 * called) if labelled else None


def summary(pictures):
    """Numbers over many pictures: IoU over all pixels, and what share of the pictures goes wrong in which way."""
    c = sum(p["confusion"] for p in pictures)
    share = np.array([p["confusion"].sum(0) / max(p["confusion"].sum(), 1) for p in pictures])       # predicted share per kind
    kind = np.array([p["kind"] for p in pictures])
    out = {"window IoU": iou(c)[1], "board IoU": iou(c)[2]}
    for k, name in ((1, "window"), (2, "board")):
        mine = [iou(p["confusion"])[k] for p in pictures if p["kind"] == name and p["confusion"][k].any()]
        other = 3 - k
        out[f"{name} photos found (IoU > 0.5)"] = np.mean(np.array(mine) > 0.5)
        out[f"{name} pixels called {KINDS[other]}"] = c[k, other] / max(c[k].sum(), 1)
        out[f"photos with neither: {name} seen"] = np.mean(share[kind == "none", k] > MIN_SHARE)
    return out


def table(columns):
    """Markdown table from {column name: {row name: number}}."""
    names = list(next(iter(columns.values())))
    lines = ["| | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for n in names:
        lines.append(f"| {n} | " + " | ".join("-" if np.isnan(c[n]) else f"{100 * c[n]:.1f} %" for c in columns.values()) + " |")
    return "\n".join(lines)


def onnx_predictor(path, threads=4):
    """predict(rgb) -> class image (h, w) uint8, with onnxruntime on the CPU."""
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return lambda rgb: session.run(None, {name: preprocess(rgb)})[0][0].argmax(0).astype(np.uint8)


def sheet(predict, pictures, path, columns=4, rows=5, width=400):
    """Contact sheet: photo | label | prediction, with the author's name (the photos are CC BY 2.0)."""
    h = width * HEIGHT // WIDTH
    out = Image.new("RGB", (columns * width, rows * (2 * h + 16)))
    draw = ImageDraw.Draw(out)
    for n, p in enumerate(pictures[:columns * rows]):
        rgb, label = view(Image.open(p["row"]["image"]), Image.open(p["row"]["label"]), *p["view"])
        x, y = n % columns * width, n // columns * (2 * h + 16)
        c = iou(p["confusion"])
        score = "" if p["kind"] == "none" else f" IoU {c[KINDS.index(p['kind'])]:.2f}"
        draw.text((x + 2, y + 2), f"{p['kind']}{score}  {p['id']}  (c) {html.unescape(p['row'].get('author', 'synthetic'))}"[:64], fill="yellow")
        for k, lab in enumerate((label, predict(rgb))):
            out.paste(Image.fromarray(overlay(rgb, lab)).resize((width - 4, h - 4)), (x, y + 16 + k * h))
    out.save(path, quality=88)


def badness(p):
    """Sorting key, worst pictures first: share of the wrong pixels."""
    c = p["confusion"]
    return -(c.sum() - np.trace(c)) / max(c.sum(), 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=ROOT / "ros_ws/src/window_washer/models/surface_seg.onnx")
    ap.add_argument("--data", default=ROOT / "data/cv")
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--sheet", type=Path, help="folder for pictures of the real photos")
    a = ap.parse_args()
    predict = onnx_predictor(a.model)

    for source, title, views in (("synth", "synthetic rooms", VIEWS), ("arm", "camera on the simulated arm", ARM_VIEWS)):
        rows, columns = load(a.data, source, a.split), {}
        for name, v in views.items():
            c, _ = measure(predict, rows, [v] * len(rows))
            columns[name] = dict(zip(NAMES, iou(c), strict=True)) | {"mean": mean_iou(c)}
        print(f"IoU, {title}, {a.split} ({len(rows)} pictures)\n\n{table(columns)}\n")
    robot = load(a.data, "robot", a.split) if available(a.data, "robot") else []
    for place in sorted({r["place"] for r in robot}):
        rows, columns = [r for r in robot if r["place"] == place], {}
        for name, v in ROBOT_VIEWS.items():
            c, seen = measure(predict, rows, [v] * len(rows))
            found = [f for f in (frame_found(p["exact"]) for p in seen) if f is not None]
            columns[name] = dict(zip(NAMES, iou(c), strict=True)) | {"mean": mean_iou(c), f"frame found ({len(found)} pictures)": np.mean(found)}
        print(f"IoU, camera of the robot, {place}, {a.split} ({len(rows)} pictures)\n\n{table(columns)}\n")
    real, columns, pictures = load(a.data, "real", a.split), {}, {}
    for name, v in VIEWS.items():
        _, pictures[name] = measure(predict, real, [v] * len(real))
        columns[name] = summary(pictures[name])
    print(f"Real {a.split} ({len(real)} photos)\n\n{table(columns)}\n")

    rgb = view(Image.open(real[0]["image"]), Image.open(real[0]["label"]))[0]
    for threads in (1, 4):
        p = onnx_predictor(a.model, threads)
        t = [(time.perf_counter(), p(rgb), time.perf_counter()) for _ in range(20)]
        print(f"{threads} CPU thread(s): {1000 * np.median([b - s for s, _, b in t]):.0f} ms per picture")

    if a.sheet:
        a.sheet.mkdir(parents=True, exist_ok=True)
        for name, kind in ((n, k) for n in ("0 deg", "close, 63 deg") for k in ("window", "board", "none")):
            worst = sorted((p for p in pictures[name] if p["kind"] == kind), key=badness)
            for page in range(0, len(worst), 20):
                sheet(predict, worst[page:page + 20], a.sheet / f"{name.split()[0].strip(',')}_{kind}_{page // 20:02d}.jpg")

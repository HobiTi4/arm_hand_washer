"""Real photos of windows and whiteboards with label images, from Open Images V7 (photos: CC BY 2.0, annotations: CC BY 4.0).

Steps, run in this order (<data> is the dataset folder, e.g. data/cv/real):
  real_photos.py select <data>     choose the photos -> photos.csv, boxes.csv. Streams ~10 GB of annotation files, stores little of it
  real_photos.py download <data>   photos -> {train,val,test}/images, the dataset's own masks -> masks_dataset/
  real_photos.py masks <data>      the missing masks from the boxes with Segment Anything ViT-B (needs torch and a GPU, see real_photos.md)
  real_photos.py label <data>      masks -> {train,val,test}/labels + index.csv; photos without a trustworthy mask are left out
  real_photos.py sheet <data> <split> <kind> <out folder>    contact sheets, to check the labels by eye
Photos rejected by eye are listed in real_photos_dropped.txt.
"""
import csv, hashlib, io, sys, urllib.request, zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HOST = "https://storage.googleapis.com/openimages/"
PHOTOS = "https://open-images-dataset.s3.amazonaws.com/"        # the CVDF mirror, at most 1024 px on the long side
DROPPED = Path(__file__).with_name("real_photos_dropped.txt")
WINDOW, BOARD = "/m/0d4v4", "/m/02d9qx"
LABEL, IGNORE = {WINDOW: 10, BOARD: 11}, 255                    # ids of the label images, the same as in classes.py
SUBSETS = ("train", "validation", "test")
MASKS = ("masks_dataset", "masks_sam")
SAM_WEIGHTS = "/sam/sam_vit_b_01ec64.pth"
EDGE = 4                    # px on each side of a mask edge that are ignored
STRIP = 0.08                # strip around a box that is ignored, share of the box's shorter side: about a window frame
MIN_SHARE = 0.15            # the largest window / board covers at least this share of the photo
N_TRAIN_WINDOWS, N_NEGATIVES, N_TEST_NEGATIVES = 2700, 500, 100

# Image-level labels (made by a classifier) that tell a view from inside a room from a facade, a car or a church window
INSIDE = ("Room,Interior design,Daylighting,Floor,Living room,Ceiling,Curtain,Window covering,Window treatment,Window blind,Bedroom,Table,"
          "Flooring,Hardwood,Furniture,Dining room,Kitchen,Bathroom,Office,Classroom").split(",")
OUTSIDE = ("Vehicle,Car,Automotive exterior,Vehicle door,Automotive window part,Land vehicle,Motor vehicle,Mode of transport,Train,"
           "Aircraft cabin,Airplane,Aircraft,Airline,Air travel,Stained glass,Place of worship,Chapel,Church,Cathedral,Gothic architecture,"
           "Byzantine architecture,Medieval architecture,Holy places,Facade,Building,Town,Brickwork,Brick,Neighbourhood,Urban area,"
           "Metropolitan area,City,Tower block,Street,Siding,Roof,Balcony,Commercial building,Mixed-use,Display window,Residential area,"
           "Human settlement,Estate,Ruins,Ancient history,Aquarium").split(",")
GLAZING = "Window,Window covering,Window treatment,Window blind,Sash window,Daylighting,Curtain,Glass".split(",")
# Things in a room that look like a window or a board: photos with them, but without a window or a board, are the negatives
SIMILAR = "Picture frame,Mirror,Television,Computer monitor,Cupboard,Poster,Refrigerator,Bookcase,Cabinetry,Shelf".split(",")


# ---- choosing the photos

def stream(path):
    """Data lines (bytes) of an annotation file, read over the network."""
    with urllib.request.urlopen(HOST + path, timeout=60) as r:
        size, got = int(r.headers["Content-Length"]), 0
        for n, line in enumerate(io.BufferedReader(r, 1 << 20)):
            got += len(line)
            if n:
                yield line
    if got != size:         # a dropped connection looks like the end of the file
        raise OSError(f"{path}: got {got} of {size} bytes")


def fetch(out, name, paths, wanted):
    """CSV rows of the photos in `wanted` from the files {subset: path}, with the subset in front. Kept in out/name for the next run."""
    if not (out / name).exists():
        wanted = {i.encode() for i in wanted}
        rows = [[s, *r] for s, p in paths.items() for r in csv.reader(x.decode() for x in stream(p) if x[:16] in wanted)]
        write_csv(out / name, rows)
        print(name, len(rows), flush=True)
    return read_csv(out / name)


def fetch_boxes(out, similar):
    """Boxes of the photos with a window, a board or a similar thing: subset, photo, class, x0, x1, y0, y1, 1 = group of or depiction."""
    if not (out / "boxes.csv").exists():
        rows = []
        for s in SUBSETS:
            path = "v6/oidv6-train-annotations-bbox.csv" if s == "train" else f"v5/{s}-annotations-bbox.csv"
            for line in stream(path):
                r = line.decode().split(",", 13)
                if r[2] in LABEL or r[2] in similar:
                    rows.append([s, r[0], r[2], *r[4:8], int("1" in r[10:12])])
        write_csv(out / "boxes.csv", rows)
        print("boxes.csv", len(rows), flush=True)
    return read_csv(out / "boxes.csv")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def write_csv(path, rows):
    part = path.with_suffix(".part")
    with open(part, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    part.replace(path)


def share(box):
    x0, x1, y0, y1 = box
    return (x1 - x0) * (y1 - y0)


def photo_kind(boxes):
    """"window" / "board" if a photo with these boxes [(class, (x0, x1, y0, y1), group of or depiction)] is usable, else None."""
    ours = [b for b in boxes if b[0] in LABEL]
    if not ours or any(bad for _, _, bad in ours):
        return None
    largest = max(ours, key=lambda b: share(b[1]))
    return None if share(largest[1]) < MIN_SHARE else "board" if largest[0] == BOARD else "window"


def view(labels):
    """"inside", "outside" or "unclear" from the image-level labels {name: confidence}."""
    a, b = (max(labels.get(x, 0) for x in names) for names in (INSIDE, OUTSIDE))
    return "unclear" if max(a, b) < 0.6 else "inside" if a > b else "outside"


def in_percent(key, percent):
    """The same pseudo-random `percent` of all keys on every run."""
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100 < percent


def split_photos(photos):
    """Set photo["split"]. Test = the dataset's own validation and test subsets and 8 % of the authors of its train boards (it has few
    boards outside train). No author is both in test and in train / val: one author often has many photos of the same room."""
    test = {p["author_url"] for p in photos if p["subset"] != "train" or p["kind"] == "board" and in_percent(p["author_url"], 8)}
    keep = []
    for p in photos:
        if p["author_url"] not in test:
            p["split"] = "val" if in_percent("val" + p["author_url"], 10) else "train"
        elif p["subset"] != "train" or p["kind"] == "board":
            p["split"] = "test"
        else:
            continue
        keep.append(p)
    return keep


def select(out):
    cache = out / "open_images"
    cache.mkdir(parents=True, exist_ok=True)
    name = dict(read_csv_url("v7/oidv7-class-descriptions.csv"))
    similar = {k for k, v in name.items() if v in SIMILAR}

    boxes, subset = defaultdict(list), {}
    for s, i, c, x0, x1, y0, y1, bad in fetch_boxes(cache, similar):
        boxes[i].append((c, (float(x0), float(x1), float(y0), float(y1)), bad == "1"))
        subset[i] = s
    kind = {i: photo_kind(b) for i, b in boxes.items()}
    maybe_negative = {i for i, b in boxes.items() if not any(c in LABEL for c, _, _ in b) and max(share(x) for _, x, _ in b) > 0.05}

    # labels of whole photos: checked by people (is there a window?) and by the classifier (what kind of place is it?)
    human = {}
    for r in fetch(cache, "human_labels.csv", {s: f"v5/{s}-annotations-human-imagelabels-boxable.csv" for s in SUBSETS}, maybe_negative):
        human[r[1], r[3]] = r[4]
    negative = {i for i in maybe_negative if human.get((i, WINDOW)) == "0" and human.get((i, BOARD)) != "1"}
    labels = defaultdict(dict)
    ids = {i for i, k in kind.items() if k} | negative
    for r in fetch(cache, "machine_labels.csv", {s: f"v5/{s}-annotations-machine-imagelabels.csv" for s in SUBSETS}, ids):
        labels[r[1]][name.get(r[3])] = float(r[4])

    photos, n_negative = [], defaultdict(int)
    for i in sorted(ids):                       # ids are random hex numbers, so this order is random but always the same
        place, test = view(labels[i]), subset[i] != "train"
        if kind[i] == "window" and (place == "outside" or place == "unclear" and not test):
            continue
        if not kind[i]:
            if place != "inside" or any(labels[i].get(x, 0) >= 0.5 for x in GLAZING) \
                    or n_negative[test] >= (N_TEST_NEGATIVES if test else N_NEGATIVES):
                continue
            n_negative[test] += 1
        photos.append({"image_id": i, "subset": subset[i], "kind": kind[i] or "none", "view": place})

    info = {}
    for r in fetch(cache, "photos_info.csv", {s: f"2018_04/{s}/" + ("train-images-boxable" if s == "train" else f"{s}-images")
                                              + "-with-rotation.csv" for s in SUBSETS}, {p["image_id"] for p in photos}):
        info[r[1]] = r
    for p in photos:
        r = info[p["image_id"]]
        p.update(landing_url=r[4], license=r[5], author_url=r[6], author=r[7], title=r[8], rotation=r[12])
    photos = split_photos([p for p in photos if p["rotation"] in ("", "0.0")])
    windows = [p["image_id"] for p in photos if p["kind"] == "window" and p["split"] != "test"]
    dropped = set(DROPPED.read_text().split()) | set(windows[N_TRAIN_WINDOWS:])
    photos = [p for p in photos if p["image_id"] not in dropped]

    write_csv(out / "photos.csv", [list(photos[0]), *(p.values() for p in photos)])
    write_csv(out / "boxes.csv", [[p["image_id"], n, c, *b] for p in photos
                                  for n, (c, b, _) in enumerate(b for b in boxes[p["image_id"]] if b[0] in LABEL)])
    count(photos)


def read_csv_url(path):
    return csv.reader(x.decode() for x in stream(path))


def count(photos):
    n = defaultdict(int)
    for p in photos:
        n[p["split"], p["kind"]] += 1
    for k, v in sorted(n.items()):
        print(*k, v)


def load(out, name="photos.csv"):
    head, *rows = read_csv(out / name)
    return [dict(zip(head, r, strict=True)) for r in rows]


def load_boxes(out):
    boxes = defaultdict(list)
    for i, n, c, *b in read_csv(out / "boxes.csv"):
        boxes[i].append((int(n), c, tuple(map(float, b))))
    return boxes


# ---- photos and masks

class RemoteFile(io.RawIOBase):
    """A file on a web server, read in pieces: a few masks out of a 400 MB zip without downloading it."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        head = {"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        with urllib.request.urlopen(urllib.request.Request(self.url, headers=head), timeout=60) as r:
            buf[:n] = r.read()
        self.pos += n
        return n


def download(out):
    photos = load(out)

    def photo(p):
        path = out / p["split"] / "images" / (p["image_id"] + ".jpg")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return 0
        try:
            with urllib.request.urlopen(f"{PHOTOS}{p['subset']}/{p['image_id']}.jpg", timeout=60) as r:
                im = Image.open(io.BytesIO(r.read())).convert("RGB")
        except OSError as e:
            print(p["image_id"], e)
            return 1
        im.thumbnail((1024, 1024))
        im.save(path, quality=92)       # without the EXIF rotation: the boxes are for the picture as it is stored
        return 0

    with ThreadPoolExecutor(16) as ex:
        print("photos failed:", sum(ex.map(photo, photos)), flush=True)

    # The dataset's own masks. They exist for boards only; the window boxes get theirs from Segment Anything.
    (out / "masks_dataset").mkdir(exist_ok=True)
    boxes, zips = load_boxes(out), defaultdict(list)
    subset = {p["image_id"]: p["subset"] for p in photos}
    for r in fetch(out / "open_images", "masks.csv", {s: f"v5/{s}-annotations-object-segmentation.csv" for s in SUBSETS},
                   {i for i, b in boxes.items() if any(c == BOARD for _, c, _ in b)}):
        i, mask_box = r[2], tuple(map(float, r[5:9]))
        for n, c, box in boxes[i]:
            if c == r[3] and max(abs(a - b) for a, b in zip(box, mask_box, strict=True)) < 0.01:
                zips[subset[i], i[0]].append((r[1], out / "masks_dataset" / f"{i}_{n}.png"))

    def masks(item):
        (s, digit), files = item
        files = [(a, b) for a, b in files if not b.exists()]
        if files:
            with zipfile.ZipFile(io.BufferedReader(RemoteFile(f"{HOST}v5/{s}-masks/{s}-masks-{digit}.zip"), 1 << 20)) as z:
                for a, b in files:
                    b.write_bytes(z.read(a))
        return len(files)

    with ThreadPoolExecutor(4) as ex:
        print("dataset masks:", sum(ex.map(masks, sorted(zips.items()))))


def sam_masks(out):
    """Masks for the boxes that have none, with Segment Anything ViT-B (Apache 2.0) and the box as the prompt -> masks_sam/."""
    import torch
    from segment_anything import SamPredictor, sam_model_registry
    sam = SamPredictor(sam_model_registry["vit_b"](checkpoint=SAM_WEIGHTS).to("cuda"))
    (out / "masks_sam").mkdir(exist_ok=True)
    boxes = load_boxes(out)
    for k, p in enumerate(load(out)):
        path = out / p["split"] / "images" / (p["image_id"] + ".jpg")
        todo = [(n, b) for n, _, b in boxes[p["image_id"]] if not any((out / d / f"{p['image_id']}_{n}.png").exists() for d in MASKS)]
        if not todo or not path.exists():
            continue
        rgb = np.asarray(Image.open(path))
        h, w = rgb.shape[:2]
        with torch.inference_mode(), torch.autocast("cuda"):
            sam.set_image(rgb)
            for n, (x0, x1, y0, y1) in todo:
                masks, _, _ = sam.predict(box=np.array([x0 * w, y0 * h, x1 * w, y1 * h]), multimask_output=True)
                best = max(masks, key=lambda m: np.prod(mask_fit(m, (x0, x1, y0, y1))))
                Image.fromarray(best).save(out / "masks_sam" / f"{p['image_id']}_{n}.png")
        if k % 200 == 0:
            print(k, flush=True)


# ---- label images

def pixels(box, h, w, margin=0.0):
    """Index of the box in an h x w picture, widened on every side by `margin` of its shorter side."""
    x0, x1, y0, y1 = box
    d = margin * min((x1 - x0) * w, (y1 - y0) * h)
    x0, x1, y0, y1 = max(x0 - d / w, 0), min(x1 + d / w, 1), max(y0 - d / h, 0), min(y1 + d / h, 1)
    return np.s_[round(y0 * h):max(round(y1 * h), round(y0 * h) + 1), round(x0 * w):max(round(x1 * w), round(x0 * w) + 1)]


def mask_fit(mask, box):
    """How well a mask fits the box it was made from: IoU of the mask's own bounding box with it, share of the box that is filled."""
    if not mask.any():
        return 0.0, 0.0
    h, w = mask.shape
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    own = (xs[0] / w, (xs[-1] + 1) / w, ys[0] / h, (ys[-1] + 1) / h)
    both = max(0, min(own[1], box[1]) - max(own[0], box[0])) * max(0, min(own[3], box[3]) - max(own[2], box[2]))
    return both / (share(own) + share(box) - both), mask[pixels(box, h, w)].mean()


def trusted(mask, box):
    """The cheap check of a mask: Segment Anything sometimes takes one pane, or the cat in front of the window."""
    iou, filled = mask_fit(mask, box)
    return iou >= 0.6 and filled >= 0.4


def grow(mask, pixels):
    for _ in range(pixels):
        a = mask.copy()
        a[1:] |= mask[:-1]
        a[:-1] |= mask[1:]
        mask = a.copy()
        mask[:, 1:] |= a[:, :-1]
        mask[:, :-1] |= a[:, 1:]
    return mask


def label_image(h, w, objects):
    """Label image from [(class, box, mask, mask is from the dataset)]. IGNORE: a thin band along the mask edges, boxes with a wrong
    mask, and what a Segment Anything mask leaves out of its box and the strip around it (wall, a person in front, or a piece of the
    frame: not known which; many boxes in the dataset leave the frame out)."""
    label = np.zeros((h, w), np.uint8)
    good = []
    for c, box, mask, from_dataset in objects:
        ok = trusted(mask, box)
        if not (ok and from_dataset):
            label[pixels(box, h, w, STRIP)] = IGNORE
        if ok:
            inside = np.zeros((h, w), bool)
            inside[pixels(box, h, w)] = True
            good.append((c, mask & inside))
    for c in {k for k, _ in good}:
        m = np.any([m for k, m in good if k == c], axis=0)
        label[m] = LABEL[c]
        label[grow(m, EDGE) & grow(~m, EDGE)] = IGNORE
    return label


def label(out):
    boxes, index = load_boxes(out), defaultdict(list)
    for p in load(out):
        i, folder = p["image_id"], out / p["split"]
        path = folder / "images" / (i + ".jpg")
        if not path.exists():
            continue
        w, h = Image.open(path).size
        objects = []
        for n, c, box in boxes[i]:
            files = [out / d / f"{i}_{n}.png" for d in MASKS]
            file = files[0] if files[0].exists() else files[1]
            objects.append((c, box, np.asarray(Image.open(file).convert("L").resize((w, h), Image.NEAREST)) > 0, file == files[0]))
        if objects:             # the photo was chosen for its largest object: no use without it
            c, box, mask, _ = max(objects, key=lambda x: share(x[1]))
            if not trusted(mask, box):
                continue
        lab = label_image(h, w, objects)
        (folder / "labels").mkdir(exist_ok=True)
        Image.fromarray(lab).save(folder / "labels" / (i + ".png"))
        p = {k: v for k, v in p.items() if k not in ("split", "rotation")}
        p.update({f"share_{k}": round(float((lab == v).mean()), 3) for k, v in (("window", 10), ("board", 11), ("ignore", IGNORE))})
        index[p["kind"], folder].append(p)
    for folder in {f for _, f in index}:
        rows = [p for (_, f), ps in sorted(index.items(), key=str) if f == folder for p in ps]
        write_csv(folder / "index.csv", [list(rows[0]), *(p.values() for p in rows)])
        listed = {p["image_id"] for p in rows}
        for file in [*(folder / "images").iterdir(), *(folder / "labels").iterdir()]:       # left out now or rejected since the last run
            if file.stem not in listed:
                file.unlink()
    for (kind, folder), ps in sorted(index.items(), key=str):
        print(folder.name, kind, len(ps))


def sheet(out, split, kind, target, columns=7, rows=5, size=270):
    """Contact sheets <target>/<split>_<kind>_NN.jpg: window blue, board green, ignored grey."""
    names = [p["image_id"] for p in load(out / split, "index.csv") if p["kind"] == kind]
    Path(target).mkdir(parents=True, exist_ok=True)
    for page in range(0, len(names), columns * rows):
        s = Image.new("RGB", (columns * size, rows * size))
        for n, i in enumerate(names[page:page + columns * rows]):
            im = Image.open(out / split / "images" / (i + ".jpg"))
            im.thumbnail((size - 4, size - 16))
            rgb = np.array(im)
            lab = np.asarray(Image.open(out / split / "labels" / (i + ".png")).resize(im.size, Image.NEAREST))
            for v, colour in ((10, (0, 90, 255)), (11, (0, 220, 60)), (IGNORE, (128, 128, 128))):
                rgb[lab == v] = 0.55 * rgb[lab == v] + 0.45 * np.array(colour)
            x, y = n % columns * size, n // columns * size
            s.paste(Image.fromarray(rgb), (x, y + 13))
            ImageDraw.Draw(s).text((x, y), i, fill="yellow")
        s.save(Path(target) / f"{split}_{kind}_{page // (columns * rows):02d}.jpg", quality=88)


if __name__ == "__main__":
    step, data, *rest = sys.argv[1:]
    {"select": select, "download": download, "masks": sam_masks, "label": label, "sheet": sheet}[step](Path(data), *rest)

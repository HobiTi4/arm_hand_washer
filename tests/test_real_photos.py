"""cv/real_photos.py: which photos are chosen, how they are split, and how boxes and masks become label images."""
import csv, io, re

import numpy as np
import pytest
from PIL import Image
import real_photos as rp

BOX = (0.2, 0.8, 0.1, 0.9)
H, W = 100, 200


def box_mask(x0, x1, y0, y1):
    m = np.zeros((H, W), bool)
    m[round(y0 * H):round(y1 * H), round(x0 * W):round(x1 * W)] = True
    return m


@pytest.mark.parametrize("boxes, kind", [
    ([(rp.WINDOW, BOX, False)], "window"),
    ([(rp.WINDOW, (0, 0.1, 0, 0.1), False), (rp.BOARD, BOX, False)], "board"),
    ([(rp.WINDOW, (0, 0.3, 0, 0.3), False)], None),                                 # too small
    ([(rp.WINDOW, BOX, False), (rp.WINDOW, (0, 0.1, 0, 0.1), True)], None),         # a group of windows somewhere: not all have a box
    ([("/m/other", BOX, False)], None),
])
def test_photo_kind(boxes, kind):
    assert rp.photo_kind(boxes) == kind


def test_view():
    assert rp.view({"Room": 0.9, "Building": 0.7}) == "inside"
    assert rp.view({"Room": 0.7, "Car": 0.9}) == "outside"
    assert rp.view({"Room": 0.5}) == "unclear"


def test_split_keeps_authors_apart():
    photos = [{"author_url": f"a{n % 250}", "subset": "train" if n % 11 else "test", "kind": ("window", "board", "none")[n % 3]}
              for n in range(500)]
    kept = rp.split_photos(photos)
    split = {s: {p["author_url"] for p in kept if p["split"] == s} for s in ("train", "val", "test")}
    assert all(split.values())
    assert not split["test"] & (split["train"] | split["val"]) and not split["train"] & split["val"]
    assert all(p["split"] == "test" for p in photos if p["subset"] == "test")


def test_wrong_masks_are_not_trusted():
    x0, x1, y0, y1 = BOX
    assert rp.trusted(box_mask(*BOX), BOX)
    assert not rp.trusted(box_mask(x0, (x0 + x1) / 2, y0, y1), BOX)                 # one pane of two
    ring = box_mask(*BOX) & ~box_mask(x0 + 0.05, x1 - 0.05, y0 + 0.05, y1 - 0.05)
    assert not rp.trusted(ring, BOX)                                                # only the frame
    assert not rp.trusted(np.zeros((H, W), bool), BOX)


def test_label_image():
    mask = box_mask(*BOX) & ~box_mask(0.4, 0.5, 0.5, 0.9)       # a person in front of it
    person, wall, middle = (80, 90), (50, 10), (30, 100)

    sam = rp.label_image(H, W, [(rp.WINDOW, BOX, mask | box_mask(0.8, 0.85, 0.4, 0.5), False)])
    assert sam[middle] == 10 and sam[wall] == 0
    assert sam[person] == rp.IGNORE                             # a person or a missed piece of the frame
    assert sam[45, 165] == rp.IGNORE and sam[45, 169] == 0      # around the box (x < 160): maybe the frame, then a mask does not count
    assert set(sam[50, 160 - rp.EDGE:160 + rp.EDGE]) == {rp.IGNORE} and sam[50, 160 - rp.EDGE - 1] == 10

    board = rp.label_image(H, W, [(rp.BOARD, BOX, mask, True)])
    assert board[middle] == 11 and board[person] == 0           # masks of the dataset were checked by people

    bad = rp.label_image(H, W, [(rp.WINDOW, BOX, np.zeros((H, W), bool), False)])
    assert set(np.unique(bad)) == {0, rp.IGNORE} and bad[middle] == rp.IGNORE


def test_board_covers_window_whatever_the_order():
    window, board = (rp.WINDOW, BOX, box_mask(*BOX), True), (rp.BOARD, BOX, box_mask(0.2, 0.6, 0.1, 0.9), True)
    a, b = rp.label_image(H, W, [window, board]), rp.label_image(H, W, [board, window])
    assert (a == b).all() and a[50, 80] == 11 and a[50, 140] == 10


def test_label_step_leaves_only_indexed_photos(tmp_path):
    (tmp_path / "train" / "images").mkdir(parents=True)
    photos, boxes = [["image_id", "split", "kind", "author", "license", "rotation"]], []
    for i, kind in (("good", "window"), ("wrong", "window"), ("empty", "none")):
        photos.append([i, "train", kind, "A, B", "CC BY", "0.0"])
        Image.new("RGB", (W, H)).save(tmp_path / "train" / "images" / f"{i}.jpg")
        if kind == "window":
            boxes.append([i, 0, rp.WINDOW, *BOX])
    (tmp_path / "masks_sam").mkdir()
    Image.fromarray(box_mask(*BOX)).save(tmp_path / "masks_sam" / "good_0.png")
    Image.fromarray(box_mask(0.2, 0.3, 0.1, 0.2)).save(tmp_path / "masks_sam" / "wrong_0.png")
    rp.write_csv(tmp_path / "photos.csv", photos)
    rp.write_csv(tmp_path / "boxes.csv", boxes)
    rp.label(tmp_path)

    index = list(csv.DictReader(open(tmp_path / "train" / "index.csv")))
    assert {(p["image_id"], p["author"], p["license"]) for p in index} == {("good", "A, B", "CC BY"), ("empty", "A, B", "CC BY")}
    for folder in ("images", "labels"):
        assert {f.stem for f in (tmp_path / "train" / folder).iterdir()} == {"good", "empty"}
    lab = np.asarray(Image.open(tmp_path / "train" / "labels" / "good.png"))
    assert lab.shape == (H, W) and lab.dtype == np.uint8 and lab[50, 100] == 10
    assert not np.asarray(Image.open(tmp_path / "train" / "labels" / "empty.png")).any()


def test_stream_notices_a_dropped_connection(monkeypatch):
    class Reply(io.BytesIO):
        headers = {"Content-Length": "100"}

    monkeypatch.setattr(rp.urllib.request, "urlopen", lambda *a, **k: Reply(b"head\nrow\n"))
    rows = rp.stream("x.csv")
    assert next(rows) == b"row\n"
    with pytest.raises(OSError):
        next(rows)


def test_dropped_list_holds_photo_ids():
    ids = rp.DROPPED.read_text().split()
    assert len(ids) == len(set(ids)) and all(re.fullmatch("[0-9a-f]{16}", i) for i in ids)

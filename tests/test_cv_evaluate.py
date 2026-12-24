"""The measures of the segmentation model (cv/evaluate.py)."""
import classes
import evaluate
import numpy as np
import pytest
from PIL import Image

H, W = classes.HEIGHT, classes.WIDTH


def test_view_turns_picture_and_label_together():
    # the label of a photo in 4:3, and the photo itself in two colours, so that every pixel can be checked
    label = np.zeros((768, 1024), np.uint8)
    label[200:380, 300:700] = classes.WINDOW
    rgb = np.where(label[..., None] == classes.WINDOW, 200, 50).astype(np.uint8).repeat(3, 2)
    for roll in (0, 63, 180, 270):
        seen, lab = evaluate.view(Image.fromarray(rgb), Image.fromarray(label), roll)
        assert seen.shape == (H, W, 3) and lab.shape == (H, W)
        agree = (seen[..., 0] > 125) == (lab == classes.WINDOW)
        assert agree[lab != classes.IGNORE].mean() > 0.995, roll
        assert (lab == classes.WINDOW).sum() == pytest.approx(180 * 400 * (640 / 1024) ** 2, rel=0.02)
        assert (lab == classes.IGNORE).any() == (roll in (63, 270)), roll       # empty corners do not count
    upright, upside_down = (evaluate.view(Image.fromarray(rgb), Image.fromarray(label), r)[1] for r in (0, 180))
    assert (upright == upside_down[::-1, ::-1]).mean() > 0.995


def test_close_view_shows_one_quarter_of_the_target():
    label = np.zeros((768, 1024), np.uint8)
    label[300:500, 400:600] = classes.BOARD
    rgb = np.zeros((768, 1024, 3), np.uint8)
    rgb[300:500, 400:600] = 200
    for corner in range(4):
        seen, lab = evaluate.view(Image.fromarray(rgb), Image.fromarray(label), 0, corner)      # 200 px -> 640 px, more than 4 x 0.625
        y, x = np.nonzero(lab == classes.BOARD)
        assert ((seen[..., 0] > 100) == (lab == classes.BOARD)).mean() > 0.99
        # the board is 500 px large, the middle of the view is a quarter of that away from two of its sides
        left, top = (195, 55) if corner == 0 else (-55, -195) if corner == 3 else (x.min(), y.min())
        assert x.min() == pytest.approx(max(left, 0), abs=2) and y.min() == pytest.approx(max(top, 0), abs=2)
        assert (lab == classes.BOARD).mean() > 0.4


def test_summary_counts_what_goes_wrong():
    def picture(kind, label, predicted):
        return {"kind": kind, "confusion": evaluate.kind_confusion(np.array(label), np.array(predicted))}

    s = evaluate.summary([
        picture("window", [10, 10, 10, 10, 0, 0, 255], [1, 2, 2, 4, 0, 0, 3]),      # a quarter of the window is called board
        picture("window", [10, 10, 10, 10, 0, 0, 0], [0, 0, 0, 2, 0, 0, 0]),        # mostly missed
        picture("board", [11, 11, 0, 0, 0, 0, 0], [3, 4, 0, 0, 0, 0, 0]),
        picture("none", [0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 4, 4]),              # a board that is not there
    ])
    assert s["window IoU"] == pytest.approx(4 / 8) and s["board IoU"] == pytest.approx(2 / 5)
    assert s["window photos found (IoU > 0.5)"] == 0.5 and s["board photos found (IoU > 0.5)"] == 1
    assert s["window pixels called board"] == pytest.approx(1 / 8) and s["board pixels called window"] == 0
    assert s["photos with neither: board seen"] == 1 and s["photos with neither: window seen"] == 0


def test_iou_of_the_five_classes():
    label = np.array([0, 1, 1, 2, 3, 255])
    c = evaluate.confusion(label, np.array([0, 1, 2, 2, 3, 4]), 5)
    assert np.allclose(evaluate.iou(c), [1, 0.5, 0.5, 1, np.nan], equal_nan=True)


def test_frame_found_needs_most_of_the_frame_and_little_else():
    label = np.array([1] * 10 + [2] * 40 + [0] * 50 + [255] * 20)

    def found(frame_pixels, false_pixels):
        predicted = np.where(label == classes.WINDOW_GLASS, classes.WINDOW_GLASS, classes.BACKGROUND)
        predicted[:frame_pixels] = classes.WINDOW_FRAME
        predicted[60:60 + false_pixels] = predicted[100:] = classes.WINDOW_FRAME       # wrong in the background; ignored pixels do not count
        return evaluate.frame_found(evaluate.confusion(label, predicted, 5))

    assert found(10, 0) and found(6, 5)
    assert not found(4, 0) and not found(10, 11)
    assert evaluate.frame_found(evaluate.confusion(np.zeros(5, int), np.ones(5, int), 5)) is None      # no frame to find


def test_mean_iou_leaves_out_classes_without_labels():
    c = evaluate.confusion(np.array([0, 0, 1, 1]), np.array([0, 3, 1, 1]), 5)
    assert evaluate.mean_iou(c) == pytest.approx((0.5 + 1) / 2)

"""Class ids, colours and preprocessing shared by the cv scripts."""
import classes
import numpy as np


def test_preprocess_gives_the_model_input():
    rgb = np.zeros((720, 1280, 3), np.uint8)
    rgb[:, 640:] = 255                                   # left half black, right half white
    x = classes.preprocess(rgb)
    assert x.shape == (1, 3, 360, 640) and x.dtype == np.float32
    assert np.allclose(x[0, :, 100, 10], -classes.MEAN / classes.STD)
    assert np.allclose(x[0, :, 100, 630], (1 - classes.MEAN) / classes.STD)


def test_overlay_paints_only_the_labelled_pixels():
    rgb = np.full((4, 4, 3), 100, np.uint8)
    label = np.zeros((4, 4), np.uint8)
    label[0, 0] = classes.WINDOW_GLASS
    out = classes.overlay(rgb, label, alpha=1.0)
    assert tuple(out[0, 0]) == classes.COLOURS[classes.WINDOW_GLASS]
    assert (out[1:] == 100).all()

"""Shared by all cv scripts: class ids of the label images, colours, input size and preprocessing of the segmentation model.

A label image is an 8-bit PNG of the photo's size with one id per pixel. The model predicts the first five; WINDOW and BOARD mark
real photos annotated without telling the frame from the surface, IGNORE pixels do not count at all.
"""
import numpy as np
from PIL import Image

BACKGROUND, WINDOW_FRAME, WINDOW_GLASS, BOARD_FRAME, BOARD_SURFACE = range(5)
NAMES = ("background", "window_frame", "window_glass", "board_frame", "board_surface")   # index = class id = model output channel
WINDOW, BOARD = 10, 11      # window / board, frame or surface unknown
IGNORE = 255

COLOURS = {                 # RGB, for overlays only
    BACKGROUND: (0, 0, 0), WINDOW_FRAME: (255, 140, 0), WINDOW_GLASS: (0, 170, 255), BOARD_FRAME: (220, 0, 160),
    BOARD_SURFACE: (60, 200, 60), WINDOW: (120, 120, 255), BOARD: (170, 220, 90), IGNORE: (128, 128, 128),
}

WIDTH, HEIGHT = 640, 360    # model input
MEAN = np.array([0.485, 0.456, 0.406], np.float32)      # ImageNet
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(rgb):
    """RGB image (h, w, 3) uint8 -> model input (1, 3, HEIGHT, WIDTH) float32. Other sizes are stretched: feed 16:9 images."""
    if rgb.shape[:2] != (HEIGHT, WIDTH):
        rgb = np.asarray(Image.fromarray(rgb).resize((WIDTH, HEIGHT), Image.BILINEAR))
    x = (rgb.astype(np.float32) / 255 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def colourize(label):
    """Label image (h, w) -> RGB picture of the classes."""
    lut = np.zeros((256, 3), np.uint8)
    for k, c in COLOURS.items():
        lut[k] = c
    return lut[label]


def overlay(rgb, label, alpha=0.45):
    """The photo with the classes painted over it; the background stays as it is."""
    out = np.where((label == BACKGROUND)[..., None], rgb, (1 - alpha) * rgb + alpha * colourize(label))
    return out.astype(np.uint8)

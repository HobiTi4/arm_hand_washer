"""The picture for people: what the camera sees, what the segmentation made of it and the surface found. No ROS."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import window_washer.cv_path  # noqa: F401  (classes)
from classes import WIDTH, overlay  # isort: skip

FONT_SIZE = 12
LINE = 18                       # [px] height of the text line at the top
RED, WHITE = (255, 40, 40), (255, 255, 255)


def outline_points(view, window):
    """Pixels (n, 2) along the four edges of the Window in the picture of the View, NaN where they are behind the camera."""
    corners = window.corners()
    t = np.linspace(0, 1, 100)[:, None]
    line = np.concatenate([a + t * (b - a) for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True)])
    x, y, z = ((line - view.p) @ view.R).T
    z = np.where(z > 0.05, z, np.nan)
    fx, fy, cx, cy = view.K
    return np.column_stack([fx * x / z + cx, fy * y / z + cy])


def draw(rgb, text, view=None, window=None):
    """RGB picture, WIDTH wide: rgb, the classes of the View painted over it, the outline of the Window (red), and the text."""
    height = round(rgb.shape[0] * WIDTH / rgb.shape[1])
    image = Image.fromarray(np.ascontiguousarray(rgb)).resize((WIDTH, height), Image.BILINEAR)
    if view is not None:
        image = Image.fromarray(overlay(np.asarray(image), view.label))
    pen = ImageDraw.Draw(image)
    if view is not None and window is not None:
        points = outline_points(view, window)
        for a, b in zip(points[:-1], points[1:], strict=True):
            if np.abs(np.r_[a, b]).max() < 10 * WIDTH:      # False for NaN too
                pen.line([*a, *b], fill=RED, width=3)
    font = ImageFont.load_default(FONT_SIZE)
    while pen.textlength(text, font) > WIDTH - 8:
        text = text[:-5] + "..."
    pen.rectangle((0, 0, WIDTH, LINE), fill=(0, 0, 0))
    pen.text((4, 2), text, fill=WHITE, font=font)
    return np.asarray(image)

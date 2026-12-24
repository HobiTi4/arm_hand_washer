"""The live picture for people: classes, outline of the surface found, one line of text."""
import classes
import numpy as np
from test_surface_detector import CORNERS, make_window, picture
from window_washer.live_view import LINE, draw, outline_points


def test_the_outline_lies_on_the_edges_of_the_glass():
    window = make_window()
    view = picture(window, *CORNERS[0])
    p = outline_points(view, window)
    ok = (p[:, 0] > 5) & (p[:, 0] < 634) & (p[:, 1] > 5) & (p[:, 1] < 354)
    assert ok.sum() > 50
    for u, v in np.rint(p[ok]).astype(int):                     # glass and frame meet within 4 px
        around = view.label[v - 4:v + 5, u - 4:u + 5]
        assert (around == classes.WINDOW_GLASS).any() and (around == classes.WINDOW_FRAME).any()


def test_picture_with_and_without_evaluation():
    window = make_window()
    view = picture(window, *CORNERS[0])
    rgb = np.full((720, 1280, 3), 100, np.uint8)
    plain = draw(rgb, "NOT EVALUATED: the arm moves")
    assert plain.shape == (360, 640, 3)
    assert (plain[LINE + 1:] == 100).all() and (plain[:LINE] > 200).any() and (plain[:LINE] == 0).any()
    seen = draw(rgb, "x" * 500, view, window)                   # a long text is cut
    below = seen[LINE + 1:]
    glass, red = view.label[LINE + 1:] == classes.WINDOW_GLASS, (below == (255, 40, 40)).all(-1)
    assert red.sum() > 300
    assert (below[glass & ~red] == classes.overlay(np.full((1, 1, 3), 100, np.uint8), np.full((1, 1), classes.WINDOW_GLASS))[0, 0]).all()
    assert not (draw(rgb, "", view)[LINE + 1:] == (255, 40, 40)).all(-1).any()      # no window yet, no outline


def test_a_window_behind_the_camera_draws_nothing():
    window = make_window()
    view = picture(window, (0.0, 0.0, 0.45), (-1.0, 0.0, 0.45))
    assert not (draw(np.zeros((360, 640, 3), np.uint8), "", view, window)[LINE + 1:] == (255, 40, 40)).all(-1).any()

"""SurfaceDetector on pictures of an ideal window or board, computed here: labels and depth by intersecting the pixel rays."""
import classes
import numpy as np
import pytest
from PIL import Image
from window_washer.surface_detector import SurfaceDetector, View, segment_upright
from window_washer.window import Window

LIP, BAR = 0.015, 0.05
K = (463.0, 463.0, 319.5, 179.5)
RIGHT = np.array([[0.0, 0, -1], [-1, 0, 0], [0, 1, 0]])        # window axes of a window that faces the arm


def make_window(yaw=0.1, kind="window"):
    c, s = np.cos(yaw), np.sin(yaw)
    return Window(np.array([0.8, 0.05, 0.45]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ RIGHT, 0.8, 1.0, kind=kind)


def picture(w, position, target, posts=(), behind=0.0):
    """View from `position` towards `target` (link_base) of the window w: glass without depth (or `behind` metres behind it),
    frame bars LIP in front of it, vertical posts (u0, u1) like the frame. A board has depth."""
    position = np.asarray(position, float)
    z = np.asarray(target, float) - position
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    v, u = np.mgrid[:360, :640]
    rays = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u, float)], -1) @ R.T @ w.rotation     # window axes
    p = (position - w.position) @ w.rotation

    def hit(height):
        t = (height - p[2]) / rays[..., 2]
        return t, p[0] + t * rays[..., 0], p[1] + t * rays[..., 1]

    def surface(a, b):
        free = (abs(a) < w.width / 2) & (abs(b) < w.height / 2)
        for lo, hi in posts:
            free &= (a < lo) | (a > hi)
        return free

    t_front, a, b = hit(LIP)
    front = (abs(a) < w.width / 2 + BAR) & (abs(b) < w.height / 2 + BAR) & ~surface(a, b)
    t_glass, a2, b2 = hit(0.0)
    glass = surface(a, b) & surface(a2, b2)
    side = surface(a, b) & ~glass                               # the inner side of a bar
    frame_id, glass_id = ((classes.WINDOW_FRAME, classes.WINDOW_GLASS) if w.kind == "window"
                          else (classes.BOARD_FRAME, classes.BOARD_SURFACE))
    label = np.select([front | side, glass], [frame_id, glass_id], 0).astype(np.uint8)
    on_surface = t_glass if w.kind == "board" else hit(-behind)[0] if behind else 0.0
    return View(label, np.select([front, glass], [t_front, on_surface], 0.0), K, R, position)


CORNERS = [((0.0, y, 0.45 + z), (0.8, 0.05 + 1.1 * y, 0.45 + 1.1 * z)) for y in (-0.25, 0.25) for z in (-0.2, 0.2)]


def detect(views, lip=LIP):
    detector = SurfaceDetector(lip)
    for v in views:
        detector.add(v)
    return detector.detect()


def cover(w, view, covered):
    """The view with something in front of the part of the window where covered(u, v) (window axes)."""
    v, u = np.mgrid[:360, :640]
    rays = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u, float)], -1) @ view.R.T @ w.rotation
    p = (view.p - w.position) @ w.rotation
    a, b = (p[i] - p[2] / rays[..., 2] * rays[..., i] for i in (0, 1))
    mask = covered(a, b)
    return View(np.where(mask, 0, view.label).astype(np.uint8), np.where(mask, 0, view.depth), view.K, view.R, view.p)


@pytest.mark.parametrize("kind", ["window", "board"])
def test_finds_the_surface_from_partial_views(kind):
    true = make_window(kind=kind)
    window, text = detect([picture(true, *c) for c in CORNERS])
    assert window is not None, text
    assert window.kind == kind and window.frame_id == "link_base"
    assert np.allclose(window.corners(), true.corners(), atol=0.0015)
    assert (window.corners() - true.position) @ true.normal == pytest.approx(0, abs=3e-4)


def test_the_glass_lies_frame_lip_behind_the_frame():
    true = make_window()
    window, _ = detect([picture(true, *c) for c in CORNERS], lip=LIP + 0.004)
    assert (window.position - true.position) @ true.normal == pytest.approx(-0.004, abs=3e-4)


def test_the_border_of_the_picture_is_not_an_edge():
    window, text = detect([picture(make_window(), (0.0, 0.0, 0.45), (0.8, 0.05, 0.45))])      # too close for top and bottom
    assert window is None and text == "bottom, top edge of the window not seen yet"
    left = [picture(make_window(), *c) for c in CORNERS[2:]]
    window, text = detect(left)
    assert window is None and text == "right edge of the window not seen yet"


def test_a_covered_edge_is_not_an_edge():
    true = make_window()
    views = [picture(true, *c) for c in CORNERS]
    window, text = detect([cover(true, v, lambda a, b: a > 0.37) for v in views])       # 3 cm inside the right edge
    assert window is None and text == "right edge of the window not seen yet"
    window, text = detect([cover(true, v, lambda a, b: (a > 0.37) & (b < 0.2)) for v in views])
    assert window is None and text == "only 30 % of the right edge of the window seen"


def test_the_part_not_seen_is_reported():
    true = make_window()
    window, text = detect([cover(true, picture(true, *c), lambda a, b: (abs(a) < 0.15) & (abs(b) < 0.25)) for c in CORNERS])
    assert window is None and text == "only 79 % of the window seen"


def test_a_post_ends_the_pane():
    true = make_window()
    window, text = detect([picture(true, *c, posts=[(0.10, 0.16)]) for c in CORNERS])
    assert window is not None, text
    assert (window.width, window.height) == pytest.approx((0.50, 1.0), abs=0.002)      # the larger pane, not both
    assert (window.position - true.position) @ true.rotation[:, 0] == pytest.approx(-0.15, abs=0.002)


def test_views_that_disagree_are_refused():
    views = [picture(make_window(), *c) for c in CORNERS]
    moved = views[0]
    views[0] = View(moved.label, moved.depth, K, moved.R, moved.p + [0.012, 0, 0])         # error of the arm or the camera mount
    window, text = detect(views)
    assert window is None and "the views disagree by" in text


def test_depth_reveals_the_wrong_kind():
    board = [picture(make_window(kind="board"), *c) for c in CORNERS]
    window, text = detect([View(np.array([0, 1, 2, 1, 2], np.uint8)[v.label], v.depth, K, v.R, v.p) for v in board])
    assert window is None and "looks like a board" in text
    curtain = [picture(make_window(), *c, behind=0.12) for c in CORNERS]
    assert detect(curtain)[0] is not None                       # depth behind the glass does not matter
    window, text = detect([View(np.array([0, 3, 4], np.uint8)[v.label], v.depth, K, v.R, v.p) for v in curtain])
    assert window is None and "does not look like a board" in text


def test_nothing_in_view():
    assert detect([]) == (None, "no window or board in view")
    empty = View(np.zeros((360, 640), np.uint8), np.ones((360, 640)), K, np.eye(3), np.zeros(3))
    assert detect([empty]) == (None, "no window or board in view")


def test_one_view_per_arm_pose_and_reset():
    detector = SurfaceDetector(LIP)
    for c in (CORNERS[0], CORNERS[1], CORNERS[0]):
        detector.add(picture(make_window(), *c))
    assert len(detector.views) == 2
    detector.reset()
    assert detector.detect() == (None, "no window or board in view")


@pytest.mark.parametrize("roll", [0, 40, 63, 90, 117, 180, 200, 270, 330])
def test_the_segmentation_sees_the_picture_upright(roll):
    """Red: the class id, green: how high the ray of the pixel points. The labels come back as the picture was taken."""
    v, u = np.mgrid[:720, :1280]
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    R = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])     # looks along x
    up = np.stack([(u - 639.5) / 926, (v - 359.5) / 926, np.ones_like(u, float)], -1) @ R[2]
    label = np.zeros((360, 640), np.uint8)
    for k in range(1, 5):
        label[40 * k:40 * k + 100, 100 * k:100 * k + 90] = k
    rgb = np.dstack([np.kron(label, np.ones((2, 2), np.uint8)), (127 + 100 * up).astype(np.uint8), np.full(up.shape, 255, np.uint8)])
    fed = []

    def segment(picture):
        fed.append(picture)
        return np.asarray(Image.fromarray(picture).resize((640, 360), Image.NEAREST))[..., 0] % 100      # the padding is 124

    result = segment_upright(segment, rgb, R)
    sideways = 45 < roll % 180 < 135
    assert result.shape == label.shape and (result != label).mean() < (0.02 if sideways else 1e-9)         # sideways: half the size
    h, w = fed[0].shape[:2]
    assert w / h == pytest.approx(16 / 9, abs=0.01)
    high, taken = fed[0][..., 1].astype(float), fed[0][..., 2] == 255
    rows, cols = np.nonzero(taken)
    down, right = (np.polyfit(x, high[taken], 1)[0] for x in (rows, cols))
    assert down < 0 and abs(right) <= abs(down)

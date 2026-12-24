"""SurfaceDetector on pictures of an ideal window or board, computed here: labels and depth by intersecting the pixel rays."""
import classes
import numpy as np
import pytest
from window_washer.surface_detector import NotFound, SurfaceDetector, View, fit_plane, segment_upright
from window_washer.window import Window
from window_washer.window_error import axis_angle_matrix

LIP, BAR = 0.015, 0.05
K = (463.0, 463.0, 319.5, 179.5)
RIGHT = np.array([[0.0, 0, -1], [-1, 0, 0], [0, 1, 0]])        # window axes of a window that faces the arm


def make_window(yaw=0.1, kind="window"):
    c, s = np.cos(yaw), np.sin(yaw)
    return Window(np.array([0.8, 0.05, 0.45]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ RIGHT, 0.8, 1.0, kind=kind)


def picture(w, position, target, posts=(), behind=0.0, lip=LIP, step=None, neighbour=None, up=1):
    """View from `position` towards `target` (link_base) of the window w: glass without depth (or `behind` metres behind it),
    frame bars `lip` in front of it, vertical posts (u0, u1) like the frame. A board has depth. step = (width, depth): the frame is a
    strip of that width around the glass and an outer frame `depth` further back. neighbour: height above the frame of another
    frame-like thing to the right. up = -1: the camera is upside down."""
    position = np.asarray(position, float)
    z = np.asarray(target, float) - position
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, up])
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

    def bars(a, b, width):
        return (abs(a) < w.width / 2 + width) & (abs(b) < w.height / 2 + width)

    t_front, a, b = hit(lip)
    front = bars(a, b, step[0] if step else BAR) & ~surface(a, b)
    t_glass, a2, b2 = hit(0.0)
    glass = surface(a, b) & surface(a2, b2)
    side = surface(a, b) & ~glass                               # the inner side of a bar
    frame_id, glass_id = ((classes.WINDOW_FRAME, classes.WINDOW_GLASS) if w.kind == "window"
                          else (classes.BOARD_FRAME, classes.BOARD_SURFACE))
    others = np.zeros_like(front)
    t_others = np.zeros_like(t_front)
    if step:
        t_others, a3, b3 = hit(lip - step[1])
        others = bars(a3, b3, BAR) & ~bars(a3, b3, step[0]) & ~front & ~side & ~glass
    if neighbour is not None:
        t_others, a3, b3 = hit(lip + neighbour)
        others = (a3 > w.width / 2 + BAR + 0.05) & (a3 < w.width / 2 + 0.6) & (abs(b3) < 0.6)
    label = np.select([front | side, glass, others], [frame_id, glass_id, frame_id], 0).astype(np.uint8)
    on_surface = t_glass if w.kind == "board" else hit(-behind)[0] if behind else 0.0
    return View(label, np.select([front, glass, others], [t_front, on_surface, t_others], 0.0), K, R, position)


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


@pytest.mark.parametrize("kind", ["window", "board"])
@pytest.mark.parametrize("pitch", [-0.5, 0.5])
def test_a_camera_tilted_on_its_mount_is_noticed(kind, pitch):
    """Half a degree up or down puts the plane ~5 mm off. In every view the errors of opposite sides cancel, so the view as a whole
    looks right. Camera positions and directions of view_poses (config/poc.yaml); the last two are upside down."""
    poses = [((-0.11, -0.35, 0.67), (0.91, 0.21, 0.36), 1), ((-0.05, -0.45, 0.49), (0.73, 0.54, 0.42), 1), ((-0.13, -0.37, 0.43), (0.94, 0.21, 0.29), 1),
             ((-0.14, -0.10, 0.77), (0.75, 0.03, -0.66), -1), ((-0.14, -0.08, 0.79), (0.89, 0.24, -0.39), -1)]
    true = Window(np.array([0.75, 0.0, 0.45]), RIGHT, 0.8, 1.0, kind=kind)
    views = [picture(true, p, np.add(p, d), up=up) for p, d, up in poses]
    assert detect(views)[0] is not None
    mount = axis_angle_matrix([1, 0, 0], np.radians(pitch))
    window, text = detect([View(v.label, v.depth, K, v.R @ mount, v.p) for v in views])
    assert window is None and "the views disagree by" in text


def test_two_views_do_not_check_the_mount():
    small = Window(np.array([0.8, 0.0, 0.45]), RIGHT, 0.5, 0.4)
    views = [picture(small, (0.0, y, 0.45), (0.8, 0.0, 0.45)) for y in (0.0, 0.2, -0.2)]
    window, text = detect(views[:2])
    assert window is None and "only 2 views show enough of the frame" in text
    assert detect(views)[0] is not None


@pytest.mark.parametrize("width", [0.015, 0.025])
def test_only_the_frame_next_to_the_glass_gives_the_plane(width):
    true = make_window()
    window, text = detect([picture(true, *c, step=(width, 0.02)) for c in CORNERS])      # the outer frame lies 2 cm further back
    assert window is not None, text
    assert np.abs((window.corners() - true.position) @ true.normal).max() < 0.0015
    assert "frame 20-40 mm from the glass: -20" in text


def test_another_frame_beside_the_window_does_not_count():
    true = make_window()
    window, text = detect([picture(true, *c, neighbour=0.004) for c in CORNERS])
    assert window is not None, text
    assert np.abs((window.corners() - true.position) @ true.normal).max() < 5e-4


def test_a_slanted_edge_is_refused():
    level = make_window()
    slanted = Window(level.position, level.rotation @ axis_angle_matrix([0, 0, 1], np.radians(2)), 0.8, 1.0)
    window, text = detect([picture(slanted, *c) for c in CORNERS])
    assert window is None and "not straight, not level" in text


def test_a_view_shifted_along_the_wall_is_refused():
    """Its distance to the surface is right, only its edges are at other places than those of the other views."""
    true = make_window()
    views = [picture(true, *c) for c in CORNERS]
    window, text = detect([View(v.label, v.depth, K, v.R, v.p + (0.04 if i == 3 else 0) * true.rotation[:, 1]) for i, v in enumerate(views)])
    assert window is None and "or the views disagree (scatter" in text


def test_the_window_ends_inside_the_scatter_of_its_edges():
    """One of the two views that see the top edge puts it 2 cm too high: the lanes must not end at the frame."""
    true = make_window()
    views = [picture(true, *c) for c in CORNERS]
    window, text = detect([View(v.label, v.depth, K, v.R, v.p + (0.02 if i == 3 else 0) * true.rotation[:, 1]) for i, v in enumerate(views)])
    assert window is not None, text
    corners = (window.corners() - true.position) @ true.rotation
    assert np.abs(corners[:, 1]).max() < 0.5 + 0.001 and np.abs(corners[:, 0]).max() < 0.4 + 0.001
    assert window.height > 0.96


def test_a_frame_that_is_not_flat_is_refused():
    rng = np.random.default_rng(0)
    points = rng.uniform(-0.5, 0.5, (3000, 3)) * [0, 1, 1] + rng.integers(0, 3, (3000, 1)) * [0.03, 0, 0] + [0.8, 0, 0]
    with pytest.raises(NotFound, match="not flat"):
        fit_plane(points, np.full(3000, 0.001), "frame")


def test_depth_reveals_the_wrong_kind():
    board = [picture(make_window(kind="board"), *c) for c in CORNERS]
    window, text = detect([View(np.array([0, 1, 2, 1, 2], np.uint8)[v.label], v.depth, K, v.R, v.p) for v in board])
    assert window is None and "looks like a board" in text
    curtain = [picture(make_window(), *c, behind=0.12) for c in CORNERS]
    assert detect(curtain)[0] is not None                       # depth behind the glass does not matter
    window, text = detect([View(np.array([0, 3, 4], np.uint8)[v.label], v.depth, K, v.R, v.p) for v in curtain])
    assert window is None and "does not look like a board" in text


def test_depth_reveals_the_wrong_kind_whatever_the_lip():
    board = [picture(make_window(kind="board"), *c, lip=0.003) for c in CORNERS]        # 27 mm in front of the assumed glass
    window, text = detect([View(np.array([0, 1, 2, 1, 2], np.uint8)[v.label], v.depth, K, v.R, v.p) for v in board], lip=0.03)
    assert window is None and "looks like a board" in text
    blind = [picture(make_window(), *c, behind=0.02) for c in CORNERS]
    window, text = detect([View(np.array([0, 3, 4], np.uint8)[v.label], v.depth, K, v.R, v.p) for v in blind])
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


@pytest.mark.parametrize("roll", [0, 40, 80, 100, 180, 200, 260, 280, 330])
def test_the_segmentation_sees_no_picture_upside_down(roll):
    """Red: the class id, green: how high the ray of the pixel points. The labels come back as the picture was taken."""
    v, u = np.mgrid[:360, :640]
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    R = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])     # looks along x
    up = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u, float)], -1) @ R[2]
    label = np.random.default_rng(0).integers(0, 5, (360, 640), np.uint8)
    fed = []
    result = segment_upright(lambda picture: fed.append(picture) or picture[..., 0], np.dstack([label, (127 + 100 * up).astype(np.uint8), label]), R)
    assert (result == label).all()
    assert fed[0][:180, :, 1].mean() > fed[0][180:, :, 1].mean()

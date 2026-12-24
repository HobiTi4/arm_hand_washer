"""The ChArUco board in drawn pictures, and the camera on the flange from them. Here because it needs the OpenCV of the image. The arm that
is not built as its model says: test_arm_calibration.py."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(getattr(cv2, "aruco", None), "CharucoBoard_create"):
    pytest.skip("needs the OpenCV 4.6 of the image", allow_module_level=True)
from hand_eye import DICTIONARIES, OWN, Board, calibrate, markers_in  # noqa: E402

K = np.array([[919.0, 0, 641], [0, 919, 362], [0, 0, 1]])
CAMERA = cv2.Rodrigues(np.array([0.03, -0.06, 0.05]))[0], np.array([-0.04, -0.105, -0.012])        # on the flange, as on the real arm


def drawn(spec, first):
    """Picture of a board, 10 px per mm; first: which squares are white (0, 1), makers differ."""
    columns, rows, square, marker, name = spec
    side, inner, n = int(10 * square), int(10 * marker), 0
    out, dictionary = np.full((rows * side, columns * side), 255, np.uint8), cv2.aruco.getPredefinedDictionary(DICTIONARIES[name])
    for r in range(rows):
        for c in range(columns):
            if (c + r) % 2 != first:
                out[r * side:(r + 1) * side, c * side:(c + 1) * side] = 0
                continue
            y, x = r * side + (side - inner) // 2, c * side + (side - inner) // 2
            out[y:y + inner, x:x + inner] = cv2.aruco.drawMarker(dictionary, n, inner)
            n += 1
    return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)


def seen(page, spec, board, camera, rng):
    """What a camera at (R, p) sees of the board at (R, p)."""
    w, h = spec[0] * spec[2] / 1000, spec[1] * spec[2] / 1000
    corners = (np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]]) @ board[0].T + board[1] - camera[1]) @ camera[0]
    pixels = (corners[:, :2] / corners[:, 2:] * 919 + [641, 362]).astype(np.float32)
    ph, pw = page.shape[:2]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]) - 0.5, pixels)
    image = cv2.warpPerspective(cv2.GaussianBlur(page, (0, 0), 3), H, (1280, 720), borderValue=(120, 120, 120))
    return np.clip(cv2.GaussianBlur(image, (0, 0), 0.8) * 0.7 + 30 + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("spec, first", [(OWN, 1), ((6, 6, 46.67, 34.0, "4X4_50"), 0), ((6, 6, 46.67, 34.0, "4X4_50"), 1), ((14, 9, 20.0, 15.0, "5X5_100"), 1)])
def test_camera_on_the_flange(spec, first):
    rng, page, board = np.random.default_rng(0), drawn(spec, first), Board(*spec)
    middle, place = np.array([spec[0], spec[1], 0]) * spec[2] / 2000, (cv2.Rodrigues(np.array([0.1, 0.05, 0.3]))[0], np.array([0.2, 0.1, 0.9]))
    flanges, views = [], []
    while len(views) < 12:
        look = cv2.Rodrigues(rng.uniform(-0.3, 0.3, 3) + [0, 0, rng.choice([0, np.pi])])[0]
        R = place[0] @ look
        p = place[0] @ middle + place[1] + R @ np.r_[rng.uniform(-0.03, 0.03, 2), -rng.uniform(0.45, 0.6)]
        image = seen(page, spec, place, (R, p), rng)
        if (view := board.find(image)) is not None:
            views.append(view)
            Rf = R @ CAMERA[0].T
            flanges.append((Rf, p - Rf @ CAMERA[1]))
    (R, p), report = calibrate(flanges, views, K, board)
    assert np.linalg.norm(p - CAMERA[1]) < 0.0005 and np.linalg.norm(R - CAMERA[0]) < 0.001 and report["pixels"] < 0.5
    assert markers_in(image)[0][1].startswith(spec[4].split("_")[0])


def test_nonsense_is_refused():
    board = Board(*OWN)
    assert board.find(np.full((720, 1280, 3), 90, np.uint8)) is None
    with pytest.raises(ValueError, match="are needed"):
        calibrate([], [], K, board)
    with pytest.raises(ValueError, match="not a board"):
        Board(6, 6, 30, 40, "4X4_50")

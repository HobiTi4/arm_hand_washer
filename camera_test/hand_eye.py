"""Where the camera sits on the flange, from pictures of a ChArUco board (make_charuco.py) in several arm poses.

Everything in metres; a pose is (R, p): x_parent = R @ x + p. No ROS here.
"""
import cv2
import numpy as np

MIN_CORNERS = 10         # of one picture
MIN_VIEWS = 8
DICTIONARIES = {n.removeprefix("DICT_"): getattr(cv2.aruco, n) for n in dir(cv2.aruco) if n.startswith("DICT_") and n[5].isdigit()}
OWN = (8, 6, 31.0, 23.0, "5X5_100")                            # the board of make_charuco.py


class Board:
    """A ChArUco board: columns and rows of squares, side of a square and of a marker [mm], dictionary (a key of DICTIONARIES)."""

    def __init__(self, columns, rows, square, marker, dictionary):
        if not (3 <= columns <= 40 and 3 <= rows <= 40 and 0 < marker < square <= 200) or dictionary not in DICTIONARIES:
            raise ValueError(f"not a board: columns, rows, square mm, marker mm (smaller), one of {', '.join(DICTIONARIES)}")
        self.spec, self.side = (columns, rows, float(square), float(marker), dictionary), square / 1000
        self.dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARIES[dictionary])
        grid = np.mgrid[1:rows, 1:columns].reshape(2, -1)
        self.corners = np.column_stack([grid[1], grid[0], np.zeros(grid.shape[1])]) * self.side      # inner corners, x right, y down
        # The markers sit in the white squares, numbered row by row. Which squares are white differs between makers and versions of
        # OpenCV when the number of rows is even: both ways are tried.
        self.layouts = []
        for first in (0, 1):
            cells = [(c, r) for r in range(rows) for c in range(columns) if (c + r) % 2 == first]
            self.layouts.append((np.array(cells) + 0.5) * self.side)

    def find(self, rgb):
        """(ids (n,), pixels (n, 2)) of the inner corners seen in the picture, or None if they are fewer than MIN_CORNERS."""
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        settings = cv2.aruco.DetectorParameters_create()
        settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        markers, ids, _ = cv2.aruco.detectMarkers(grey, self.dictionary, parameters=settings)
        if ids is None or len(ids) < 4:
            return None
        ids, quads = ids[:, 0], np.array([m[0] for m in markers])
        half, best = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * self.spec[3] / 2000, None
        for centres in self.layouts:
            known = ids < len(centres)
            if known.sum() < 4:
                continue
            flat = (centres[ids[known]][:, None] + half).reshape(-1, 2)
            H, good = cv2.findHomography(flat, quads[known].reshape(-1, 2), cv2.RANSAC, 3.0)
            if H is not None and (best is None or good.sum() > best[0]):
                best = good.sum(), H, good.reshape(-1, 4).all(1).sum(), ids[known][good.reshape(-1, 4).all(1)], centres
        if best is None or best[2] < 4 or best[2] < 0.6 * len(ids):
            return None
        _, H, _, used, centres = best
        pixels = cv2.perspectiveTransform(self.corners[:, None, :2], H)[:, 0]
        # only corners next to a marker that was seen, and inside the picture
        near = np.linalg.norm(self.corners[:, None, :2] - centres[used], axis=2).min(1) < 0.8 * self.side
        window = max(3, int(np.sqrt(abs(np.linalg.det(H[:2, :2]))) / H[2, 2] * self.side * (1 - self.spec[3] / self.spec[2]) / 2))
        h, w = grey.shape
        near &= (pixels > window + 2).all(1) & (pixels < [w - window - 3, h - window - 3]).all(1)
        if near.sum() < MIN_CORNERS:
            return None
        found = np.flatnonzero(near)
        exact = cv2.cornerSubPix(grey, pixels[found].astype(np.float32)[:, None].copy(), (window, window), (-1, -1),
                                 (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))[:, 0].astype(float)
        keep = np.linalg.norm(exact - pixels[found], axis=1) < window
        found, exact = found[keep], exact[keep]
        if len(found) < MIN_CORNERS or np.linalg.svd(self.corners[found] - self.corners[found].mean(0), compute_uv=False)[1] < self.side:
            return None
        return found, exact

    def pose(self, view, K):
        """(R, p) of the board in the camera."""
        ids, points = view
        _, r, t = cv2.solvePnP(self.corners[ids], points, K, None, flags=cv2.SOLVEPNP_IPPE)
        r, t = cv2.solvePnPRefineLM(self.corners[ids], points, K, None, r, t)
        return cv2.Rodrigues(r)[0], t[:, 0]


def markers_in(rgb):
    """[(number of markers, dictionary, smallest and largest id)] seen in the picture, the most first: what board is this?"""
    grey, out = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), []
    for name, value in DICTIONARIES.items():
        ids = cv2.aruco.detectMarkers(grey, cv2.aruco.getPredefinedDictionary(value))[1]
        if ids is not None and len(ids) >= 3:
            out.append((len(ids), name, int(ids.min()), int(ids.max())))
    return sorted(out, reverse=True)


def _project(x, flanges, K, seen, corners):
    """Pixels (n, 2) of the corners `seen` [ids of each picture]; x = rotation vectors and positions of camera on flange and board in base."""
    Rc, Rb = cv2.Rodrigues(x[:3])[0], cv2.Rodrigues(x[6:9])[0]
    world, out = corners @ Rb.T + x[9:], []
    for (R, p), ids in zip(flanges, seen, strict=True):
        c = ((world[ids] - p) @ R - x[3:6]) @ Rc
        out.append(np.column_stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]]))
    return np.concatenate(out)


def calibrate(flanges, views, K, board, limit=3.0):
    """((R, p) of the camera's optical frame on the flange, report dict) from flange poses in link_base and what board.find() returned.

    ValueError if there are too few views, they are too much alike, or the result does not explain the pictures."""
    if len(flanges) < MIN_VIEWS:
        raise ValueError(f"only {len(flanges)} pictures show the board, {MIN_VIEWS} are needed")
    boards = [board.pose(v, K) for v in views]
    turns = [np.degrees(np.arccos(np.clip((np.trace(flanges[0][0].T @ R) - 1) / 2, -1, 1))) for R, _ in flanges]
    if max(turns) < 10:
        raise ValueError("the arm has hardly turned between the pictures")
    Rc, pc = cv2.calibrateHandEye([R for R, _ in flanges], [p for _, p in flanges], [R for R, _ in boards], [p for _, p in boards], method=cv2.CALIB_HAND_EYE_PARK)
    pc = pc[:, 0]
    R0, p0 = flanges[0]
    Rb, pb = R0 @ Rc @ boards[0][0], R0 @ (Rc @ boards[0][1] + pc) + p0
    x, seen = np.r_[cv2.Rodrigues(Rc)[0][:, 0], pc, cv2.Rodrigues(Rb)[0][:, 0], pb], [ids for ids, _ in views]
    pixels_seen = np.concatenate([p for _, p in views])
    damping = 1e-3                                             # Levenberg-Marquardt on the pixels of all corners
    error = (_project(x, flanges, K, seen, board.corners) - pixels_seen).ravel()
    for _ in range(60):
        J = np.column_stack([((_project(x + h, flanges, K, seen, board.corners) - pixels_seen).ravel() - error) / 1e-6 for h in 1e-6 * np.eye(12)])
        A = J.T @ J
        step = np.linalg.solve(A + damping * np.diag(np.diag(A)), -J.T @ error)
        new = (_project(x + step, flanges, K, seen, board.corners) - pixels_seen).ravel()
        if new @ new < error @ error:
            x, error, damping = x + step, new, damping / 5
            if np.abs(step).max() < 1e-9:
                break
        else:
            damping *= 5
    pixels = float(np.sqrt((error.reshape(-1, 2) ** 2).sum(1).mean()))
    sigma = np.sqrt(np.diag(np.linalg.inv(J.T @ J)) * (error @ error) / (len(error) - 12))
    report = {"views": len(flanges), "pixels": pixels, "position_mm": float(1000 * np.linalg.norm(sigma[3:6])),
              "angle_deg": float(np.degrees(np.linalg.norm(sigma[:3]))),
              "worst_view": max(float(np.sqrt((e**2).sum(1).mean())) for e in
                                np.split(error.reshape(-1, 2), np.cumsum([len(i) for i in seen])[:-1]))}
    if pixels > limit:
        raise ValueError(f"the pictures do not fit together ({pixels:.1f} px): did the board or the camera move, is the size of its squares right?")
    return (cv2.Rodrigues(x[:3])[0], x[3:6]), report


OFFSETS = slice(1, 6)    # joints 2..6: joint 1 only turns the base and joint 7 only the camera, the board cannot tell them apart


def calibrate_arm(sets, K, board, fk):
    """Camera on the flange and offsets of the arm's joints 2-6 with which our model of the arm explains the pictures.

    On 24 Dec 2026 they took the error from 2.4 to 0.9 px, also in a second set of pictures of the same board. But at a window, in other
    poses, they made it worse (0.9 instead of 0.4 deg): they stand for something not understood yet and count only near the board.

    sets: [[(q (7,), view)]], the board stands still within each set; fk(q) -> (R, p) of the flange.
    Returns ((R, p) of the camera, offsets (7,) [rad], report): the flange really is at fk(q + offsets). ValueError if it does not fit."""
    if sum(map(len, sets)) < MIN_VIEWS + 2:
        raise ValueError(f"only {sum(map(len, sets))} pictures show the board, {MIN_VIEWS + 2} are needed")
    (Rc, pc), _ = calibrate([fk(q) for q, _ in sets[0]], [v for _, v in sets[0]], K, board, limit=20.0)
    x = [*cv2.Rodrigues(Rc)[0][:, 0], *pc, *np.zeros(5)]
    for views in sets:
        (R, p), (Rb, pb) = fk(views[0][0]), board.pose(views[0][1], K)
        x += [*cv2.Rodrigues(R @ Rc @ Rb)[0][:, 0], *(R @ (Rc @ pb + pc) + p)]

    def residual(x):
        out, offsets, Rc = [], np.zeros(7), cv2.Rodrigues(x[:3])[0]
        offsets[OFFSETS] = x[6:11]
        for j, views in enumerate(sets):
            b = x[11 + 6 * j:17 + 6 * j]
            world = board.corners @ cv2.Rodrigues(b[:3])[0].T + b[3:]
            for q, (ids, pixels) in views:
                R, p = fk(q + offsets)
                c = ((world[ids] - p) @ R - x[3:6]) @ Rc
                out.append(np.column_stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]]) - pixels)
        return np.concatenate(out).ravel()

    x, damping = np.array(x), 1e-3
    error = residual(x)
    for _ in range(60):
        J = np.column_stack([(residual(x + h) - error) / 1e-6 for h in 1e-6 * np.eye(len(x))])
        A = J.T @ J
        new_x = x + np.linalg.solve(A + damping * np.diag(np.diag(A)), -J.T @ error)
        new = residual(new_x)
        if new @ new < error @ error:
            done = error @ error - new @ new < 1e-6 * (error @ error)
            x, error, damping = new_x, new, damping / 5
            if done:
                break
        elif (damping := damping * 5) > 1e8:
            break
    sigma = np.sqrt(np.diag(np.linalg.inv(J.T @ J)) * (error @ error) / (len(error) - len(x)))
    offsets, pixels = np.zeros(7), float(np.sqrt((error.reshape(-1, 2) ** 2).sum(1).mean()))
    offsets[OFFSETS] = x[6:11]
    if pixels > 3.0:
        raise ValueError(f"the pictures do not fit together ({pixels:.1f} px): did the board or the camera move, is the size of its squares right?")
    if np.abs(offsets).max() > np.radians(5):
        raise ValueError(f"joint offsets of {np.degrees(np.abs(offsets)).max():.1f} deg are not believable: more different poses are needed")
    return (cv2.Rodrigues(x[:3])[0], x[3:6]), offsets, {
        "views": sum(map(len, sets)), "pixels": pixels, "position_mm": float(1000 * np.linalg.norm(sigma[3:6])),
        "angle_deg": float(np.degrees(np.linalg.norm(sigma[:3]))), "offsets_deg": np.degrees(offsets).round(3).tolist()}

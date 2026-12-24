"""Where the camera sits on the flange and how the arm really is built, from pictures of a ChArUco board in several arm poses.

Everything in metres and radians; a pose is (R, p): x_parent = R @ x + p. No ROS here.

The joints of the real arm do not sit exactly where the model has them. calibrate_arm finds, from all pictures ever taken with this
mount, small deviations of every joint from the nominal model, the lens and the camera on the flange. They belong together: one of
them with another calibration gives wrong poses.
"""
import cv2
import numpy as np

MIN_CORNERS = 10         # of one picture
MIN_VIEWS = 8            # with different joint angles
SAME_POSE = np.radians(1.0)                                    # joint angles this close are the same pose: nothing new to learn
PIXEL = 0.15             # [px] scatter of a corner; with the next three it says how far a joint may be from the model
SHIFT, TURN = 0.0005, np.radians(0.2)                          # of a joint against the model: usual size [m], [rad]
LENS = 0.1, 0.3          # usual size of k1, k2
FITS = 0.6               # [px] a set of pictures that does not fit the others this well was taken with another mount
LIMIT = 1.0              # [px] of all pictures together, more is no calibration
GOOD = {"poses": 1.0, "sets": 1.5}                             # [px] at pictures that were not used, 1 px is about 0.7 mm at 0.65 m. For a whole
                                                               # run more: it is predicted from the others alone, the result uses all of them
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


def turn(v):
    """Rotation matrix of the rotation vector v (3,)."""
    a = np.linalg.norm(v)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + (k if a < 1e-9 else np.sin(a) / a * k + (1 - np.cos(a)) / a**2 * k @ k)


def turn_vector(R):
    return cv2.Rodrigues(np.asarray(R, float))[0][:, 0]


class Kinematics:
    """The flange of the arm at joint angles q. nominal: (p, R) of every joint in the one before it, from joints_of(); change (7, 6): shift
    [m] and rotation vector [rad] of every joint against it."""

    def __init__(self, nominal, change=None):
        self.nominal, self.change = nominal, np.zeros((7, 6)) if change is None else np.asarray(change, float).reshape(7, 6)
        self.fixed = [(p + c[:3], R @ turn(c[3:])) for (p, R), c in zip(nominal, self.change, strict=True)]

    def flange(self, q):
        """(R (n, 3, 3), p (n, 3)) in the base of the arm at q (n, 7)."""
        q = np.asarray(q, float).reshape(-1, 7)
        R, p, cos, sin = np.broadcast_to(np.eye(3), (len(q), 3, 3)), np.zeros((len(q), 3)), np.cos(q), np.sin(q)
        for i, (shift, axes) in enumerate(self.fixed):
            p, R = p + R @ shift, R @ axes
            c, s = cos[:, i, None], sin[:, i, None]
            R = np.stack([c * R[:, :, 0] + s * R[:, :, 1], c * R[:, :, 1] - s * R[:, :, 0], R[:, :, 2]], axis=2)
        return R, p


def joints_of(model):
    """nominal of Kinematics from a safety.SafetyModel."""
    model.fk(np.zeros(7))
    base = model.m.body("link_base").id
    out, R0, p0 = [], model.d.xmat[base].reshape(3, 3).copy(), model.d.xpos[base].copy()
    for body in model.links:
        R, p = model.d.xmat[body].reshape(3, 3).copy(), model.d.xpos[body].copy()
        out.append((R0.T @ (p - p0), R0.T @ R))
        R0, p0 = R, p
    return out


class Lens:
    """Radial distortion of the colour camera; radius: how far from the middle of the picture (in tan of the angle) it was measured. Further
    out the factor of that radius is used: the formula grows with the fourth power and would invent an error there."""

    def __init__(self, k1=0.0, k2=0.0, radius=9.0):
        self.k1, self.k2, self.radius = float(k1), float(k2), float(radius)

    def bend(self, xy):
        """Where a straight ray (n, 2) = x/z, y/z appears."""
        r2 = np.minimum((xy**2).sum(-1, keepdims=True), self.radius**2)
        return xy * (1 + self.k1 * r2 + self.k2 * r2 * r2)

    def straighten(self, image, K):
        """The picture as a camera without distortion would have taken it; K = fx, fy, cx, cy."""
        if self.k1 == self.k2 == 0:
            return image
        y, x = np.mgrid[:image.shape[0], :image.shape[1]].astype(np.float32)
        xy = self.bend(np.stack([(x - K[2]) / K[0], (y - K[3]) / K[1]], axis=-1))
        return cv2.remap(image, (xy[..., 0] * K[0] + K[2]).astype(np.float32), (xy[..., 1] * K[1] + K[3]).astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)


def _solve(residual, x, steps=60):
    """Levenberg-Marquardt with numeric derivatives -> (x, residuals, their Jacobian)."""
    x, damping = np.array(x, float), 1e-3
    error = residual(x)
    for _ in range(steps):
        J = np.column_stack([(residual(x + h) - error) / 1e-6 for h in 1e-6 * np.eye(len(x))])
        A = J.T @ J
        while damping < 1e8:
            # the floor: what no picture says anything about (the board of a run left out) stays where it is
            new_x = x + np.linalg.solve(A + damping * np.diag(np.maximum(np.diag(A), 1e-6)), -J.T @ error)
            new = residual(new_x)
            if new @ new < error @ error:
                break
            damping *= 5
        else:
            break
        done = error @ error - new @ new < 1e-6 * (error @ error)
        x, error, damping = new_x, new, damping / 5
        if done:
            break
    return x, error, J


def _rms(pixels):
    return float(np.sqrt((np.reshape(pixels, (-1, 2)) ** 2).sum(1).mean()))


def _first_guess(flanges, boards):
    """(R, p) of the camera on the flange from flange poses and the board in the camera (Park and Martin): between two pictures both see
    the same motion."""
    M, pairs = np.zeros((3, 3)), [(i, j) for i in range(len(flanges)) for j in range(i)]
    for i, j in pairs:
        M += np.outer(turn_vector(boards[i][0] @ boards[j][0].T), turn_vector(flanges[i][0].T @ flanges[j][0]))
    U, _, Vt = np.linalg.svd(M)
    Rc = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
    A = np.concatenate([flanges[i][0] - flanges[j][0] for i, j in pairs])
    b = np.concatenate([flanges[j][0] @ Rc @ boards[j][1] + flanges[j][1] - flanges[i][0] @ Rc @ boards[i][1] - flanges[i][1] for i, j in pairs])
    return Rc, np.linalg.lstsq(A, b, rcond=None)[0]


def calibrate(flanges, views, K, board, limit=3.0):
    """((R, p) of the camera's optical frame on the flange, report dict) from exact flange poses in the arm's base and what board.find()
    returned. ValueError if there are too few views, they are too much alike, or the result does not explain the pictures."""
    if len(flanges) < MIN_VIEWS:
        raise ValueError(f"only {len(flanges)} pictures show the board, {MIN_VIEWS} are needed")
    boards = [board.pose(v, K) for v in views]
    turns = [np.degrees(np.arccos(np.clip((np.trace(flanges[0][0].T @ R) - 1) / 2, -1, 1))) for R, _ in flanges]
    if max(turns) < 10:
        raise ValueError("the arm has hardly turned between the pictures")
    Rc, pc = _first_guess(flanges, boards)
    (R0, p0), (Rb, pb) = flanges[0], boards[0]
    points = _Points([np.array([R for R, _ in flanges])], [np.array([p for _, p in flanges])], [views], K, board)
    start = np.r_[turn_vector(Rc), pc, turn_vector(R0 @ Rc @ Rb), R0 @ (Rc @ pb + pc) + p0]
    x, error, J = _solve(lambda x: points.error([points.R], [points.p], x[:6], x[6:].reshape(1, 6), Lens()).ravel(), start)
    pixels = _rms(error)
    sigma = np.sqrt(np.diag(np.linalg.inv(J.T @ J)) * (error @ error) / (len(error) - 12))
    if pixels > limit:
        raise ValueError(f"the pictures do not fit together ({pixels:.1f} px): did the board or the camera move, is the size of its squares right?")
    return (turn(x[:3]), x[3:6]), {"views": len(flanges), "pixels": pixels, "position_mm": float(1000 * np.linalg.norm(sigma[3:6])),
                                   "angle_deg": float(np.degrees(np.linalg.norm(sigma[:3])))}


class _Points:
    """All corners of all pictures in flat arrays: set, picture, place on the board, pixels."""

    def __init__(self, R, p, sets, K, board):
        self.R, self.p, self.K = np.concatenate(R), np.concatenate(p), np.asarray(K, float)
        count = [len(ids) for views in sets for ids, _ in views]
        self.picture = np.repeat(np.arange(len(count)), count)
        self.set = np.repeat([i for i, views in enumerate(sets) for _ in views], count)
        self.on_board = np.concatenate([board.corners[ids] for views in sets for ids, _ in views])
        self.pixels = np.concatenate([px for views in sets for _, px in views])

    def error(self, R, p, mount, boards, lens):
        """(n, 2) [px]: where the corners should be minus where they were seen. R, p: flange of every picture; mount (6,), boards (sets, 6):
        rotation vector and position."""
        R, p = np.concatenate(R)[self.picture], np.concatenate(p)[self.picture]
        turns = np.array([turn(b[:3]) for b in boards])[self.set]
        world = np.einsum("nij,nj->ni", turns, self.on_board) + boards[self.set, 3:]
        c = (np.einsum("nji,nj->ni", R, world - p) - mount[3:]) @ turn(mount[:3])
        return lens.bend(c[:, :2] / c[:, 2:]) * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]] - self.pixels


class Calibration:
    """Kinematics, lens and camera on the flange, that belong together. low, high (7,): joint angles of the pictures it rests on."""

    def __init__(self, nominal, change, mount, lens, low, high, report):
        self.arm, self.R, self.p, self.lens = Kinematics(nominal, change), np.asarray(mount[0], float), np.asarray(mount[1], float), lens
        self.low, self.high, self.report = np.asarray(low, float), np.asarray(high, float), report

    def camera(self, q):
        """(R, p) of the camera's optical frame in the arm's base at q (7,)."""
        R, p = (x[0] for x in self.arm.flange(q))
        return R @ self.R, R @ self.p + p

    def outside(self, q):
        """[(joint 1..7, how many rad)] that q (7,) or any of q (n, 7) lies outside the calibrated angles; joint 1 only turns everything."""
        q = np.reshape(q, (-1, 7))
        over = np.maximum(np.maximum(self.low - q, q - self.high).max(0), 0)
        return [(i + 1, float(x)) for i, x in enumerate(over) if i > 0 and x > 0]

    def save(self):
        """Plain dict for a yaml file."""
        return {"kinematics": self.arm.change.tolist(), "R": self.R.tolist(), "p": self.p.tolist(), "report": self.report,
                "lens": {"k1": self.lens.k1, "k2": self.lens.k2, "radius": self.lens.radius}, "joints_from": self.low.tolist(), "joints_to": self.high.tolist()}

    @classmethod
    def load(cls, nominal, d):
        """From save(). ValueError for a file of the older calibration, which must not be mixed with this one."""
        if "joint_offsets" in d or not all(k in d for k in ("kinematics", "R", "p", "lens", "joints_from", "joints_to")):
            raise ValueError("the calibration of the camera is of an older kind, which was wrong by degrees away from the board: calibrate again (`calib`)")
        return cls(nominal, d["kinematics"], (d["R"], d["p"]), Lens(**d["lens"]), d["joints_from"], d["joints_to"], d.get("report", {}))


def different_poses(q):
    """For every row of q (n, 7) the index of the first row with the same joint angles."""
    q = np.asarray(q, float)
    first = np.arange(len(q))
    for i in range(len(q)):
        same = np.flatnonzero(np.abs(q[:i] - q[i]).max(1) < SAME_POSE)
        first[i] = first[same[0]] if len(same) else i
    return first


class _Fit:
    """x = deviations of joints 2 to 7 (joint 1 cannot be told from the place of the board), k1, k2, mount, one board pose per set."""

    def __init__(self, sets, K, board, nominal):
        self.nominal, self.sizes, self.q = nominal, [len(s) for s in sets], np.array([q for s in sets for q, _ in s])
        R, p = Kinematics(nominal).flange(self.q)
        self.points = _Points([R], [p], [[v for _, v in s] for s in sets], K, board)
        self.usual = np.r_[np.tile([SHIFT] * 3 + [TURN] * 3, 6), LENS]
        at = np.cumsum([0, *self.sizes])
        flanges = [(R[i], p[i]) for i in range(len(R))]
        first = max(range(len(sets)), key=lambda j: self.sizes[j])
        (Rc, pc), _ = calibrate(flanges[at[first]:at[first + 1]], [v for _, v in sets[first]], K, board, limit=50.0)
        boards = []
        for j, views in enumerate(sets):
            (Rf, pf), (Rb, pb) = flanges[at[j]], board.pose(views[0][1], K)
            boards.append(np.r_[turn_vector(Rf @ Rc @ Rb), Rf @ (Rc @ pb + pc) + pf])
        self.start = np.concatenate([np.zeros(38), turn_vector(Rc), pc, *boards])

    def error(self, x):
        arm = Kinematics(self.nominal, np.vstack([np.zeros(6), (x[:36] * self.usual[:36]).reshape(6, 6)]))
        R, p = arm.flange(self.q)
        return self.points.error([R], [p], x[38:44], x[44:].reshape(-1, 6), Lens(*(x[36:38] * self.usual[36:])))

    def solve(self, use=None, start=None, boards_only=False):
        """x from the pictures with use[picture] = True; boards_only: everything but the places of the boards stays as in start."""
        rows = np.ones(len(self.points.pixels), bool) if use is None else use[self.points.picture]
        x0 = self.start if start is None else start
        if boards_only:
            return np.r_[x0[:44], _solve(lambda b: self.error(np.r_[x0[:44], b])[rows].ravel() / PIXEL, x0[44:], 20)[0]]
        return _solve(lambda x: np.r_[self.error(x)[rows].ravel() / PIXEL, x[:38]], x0, 25)[0]


def calibrate_arm(sets, K, board, nominal):
    """Calibration from sets of pictures: [[(q (7,), view)]], the board stands still within each set. The FIRST set is the new one; older sets
    that do not fit it were taken with another mount and are left out. nominal: joints_of(model).

    report: "views", "poses" (different joint angles), "pixels" (of the fit), "left_out" (sets), "predicted" [px]: error at pictures that
    were not used, "tested_on": "sets" if whole sets with other joint angles were left out one by one, else "poses"; "good"; "why".
    ValueError if it does not fit or there are too few different pictures."""
    sets = [s for s in sets if s]
    if not sets:
        raise ValueError("no picture shows the board")
    left_out, used = [], [0]
    for j in range(1, len(sets)):
        try:
            fit = _Fit([sets[i] for i in (0, j)], K, board, nominal)
            fits = _rms(fit.error(fit.solve())) <= FITS
        except (ValueError, np.linalg.LinAlgError):
            fits = False
        (used if fits else left_out).append(j)
    fit = _Fit([sets[i] for i in used], K, board, nominal)
    first = different_poses(fit.q)
    poses = np.unique(first)
    if len(poses) < MIN_VIEWS:
        raise ValueError(f"only {len(poses)} different poses show the board, {MIN_VIEWS} are needed")
    x = fit.solve()
    pixels = _rms(fit.error(x))
    if pixels > LIMIT:
        raise ValueError(f"the pictures do not fit together ({pixels:.1f} px): did the board or the camera move, is the size of its squares right?")

    # What it knows: predict what was left out. A set counts only with joint angles that no other set has
    of_set = np.repeat(np.arange(len(used)), fit.sizes)
    own = [j for j in range(len(used)) if (np.isin(first[of_set == j], first[of_set != j])).mean() < 0.5]
    errors, picture = [], fit.points.picture
    whole = len(used) > 1 and len(own) == len(used)
    for group in range(len(used)) if whole else poses:
        test = of_set == group if whole else first == group
        y = fit.solve(use=~test, start=x)
        if whole:                                              # where the board stood in that set has to come from its own pictures
            y = fit.solve(use=test, start=y, boards_only=True)
        errors.append(fit.error(y)[test[picture]])
    predicted = _rms(np.concatenate(errors))
    seen = (fit.points.pixels - fit.points.K[:2, 2]) / [fit.points.K[0, 0], fit.points.K[1, 1]]
    radius = float(np.quantile(np.linalg.norm(seen, axis=1), 0.98))
    turned = np.ptp(fit.q, axis=0)
    why = []
    if predicted > GOOD["sets" if whole else "poses"]:
        why.append(f"pictures that were not used are {predicted:.1f} px off")
    if len(used) > 1 and not whole:
        why.append("the sets repeat the same joint angles, so they do not test each other: calibrate from another place")
    elif len(used) == 1:
        why.append("one set only: calibrate once more from another place, then the sets test each other")
    if min(turned[2], turned[4]) < np.radians(30):
        why.append(f"J3 turned only {np.degrees(turned[2]):.0f} deg and J5 {np.degrees(turned[4]):.0f} deg between the pictures")
    report = {"views": len(fit.q), "poses": len(poses), "sets": len(used), "left_out": left_out, "pixels": round(pixels, 3), "predicted": round(predicted, 3),
              "tested_on": "sets" if whole else "poses", "good": not why, "why": "; ".join(why)}
    change = np.vstack([np.zeros(6), (x[:36] * fit.usual[:36]).reshape(6, 6)])
    return Calibration(nominal, change, (turn(x[38:41]), x[41:44]), Lens(*(x[36:38] * LENS), radius), fit.q.min(0), fit.q.max(0), report)

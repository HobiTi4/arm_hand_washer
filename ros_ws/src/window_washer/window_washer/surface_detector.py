"""The window or board in front of the arm, from labelled colour images and depth, without ROS.

One picture shows only a part of the surface, so SurfaceDetector collects views from several arm poses in link_base:

1. Plane: the depth points of the frame's front face next to the glass (window: clear glass has no depth; the glass lies
   `frame_lip` behind that face) or of the board itself, RANSAC + weighted least squares over all views. One side of the frame may
   stand at another height (an opening sash beside a fixed pane): then the other three give the plane.
2. Pane: the labels of all views projected onto that plane give one map of surface and frame. In every pane a rectangle grows
   until it meets the frame on all four sides; the pane seen most is taken. Its up axis is gravity projected on the plane.
3. Edges: each edge again, exactly, where the label changes from surface to frame in the single views. Only such a change counts:
   where the picture ends, or the tool or anything else covers the surface, there is no edge. The Window ends at the inner side of
   the scatter.

Every doubt ends in a reason instead of a Window: no result is better than a wrong one. What was certain nevertheless is a Partial.
"""
from dataclasses import dataclass, field
from functools import partial

import numpy as np

import window_washer.cv_path  # noqa: F401  (classes)
from classes import BOARD_FRAME, BOARD_SURFACE, WINDOW_FRAME, WINDOW_GLASS, preprocess  # isort: skip
from window_washer.window import Window

SURFACE = {"window": WINDOW_GLASS, "board": BOARD_SURFACE}
SIDES = {"left": (0, -1), "right": (0, 1), "bottom": (1, -1), "top": (1, 1)}   # axis on the plane, direction; seen from the robot

SAME_POSE = 0.005, np.radians(0.5)  # a new view this close to an old one replaces it [m], [rad]
MAX_VIEWS = 12
ERODE = 3                       # [px] at the border of a class are not used for the plane: their depth mixes two surfaces
VIEW_POINTS = 8000              # depth points kept per view and class
MIN_POINTS = 500                # for a plane
DEPTH_NOISE = 0.0037            # [1/m] sigma of the depth / distance^2, D435i (cv/synth.py add_depth_noise)
CELL, HALF = 0.005, 1.6         # [m] cell and half size of the map; its middle is the point of the plane closest to link_base
SEED = 15                       # [cells] the rectangle grows from a square of this size
STRIP_OF_FRAME = 0.004, 0.02    # [m] from the glass: this part of the frame gives the plane of a window. Not the inner sides of the
                                # frame (they are at 0) and not an outer frame that lies further back than the sash
STRIP = 0.06                    # [m] on both sides of a coarse edge are searched for the exact one: twice MAX_EDGE_SPREAD, so that a
                                # view that is off by more still counts
MAX_LIP = 0.02                  # [m] a board's frame sticks out at most this much
MIN_EDGE_SEEN = 0.5             # share of every edge that must have been seen
MIN_INSIDE_SEEN = 0.9           # share of the surface that must have been seen (a post could hide in the rest)
MAX_EDGE_SPREAD = 0.030         # [m] between the 10 % and 90 % quantile of one edge's position: a trained model scatters by +-10 mm
MAX_EDGE_SLOPE = 0.025          # [m] by which an edge may rise or fall over its length; its ends are then half of it off, less than the
                                # 20 mm the lanes stay away from the edges (strokes.py edge_margin)
MIN_VIEWS = 3                   # that show the frame or board: fewer do not reveal a wrong camera mount
MAX_VIEW_SPREAD = 0.002         # [m] along the normal between the sides of the frame (quarters of the board) in the single views
MIN_PART_POINTS = 200           # depth points of a side or quarter in one view, for its median height
MIN_STEP = 0.008                # [m] one side of the frame may differ from the other three by at least this much: a real step. Less than
                                # that, but more than MAX_VIEW_SPREAD, looks like a tilted camera and is refused
MIN_EDGE_LENGTH = 0.15          # [m] of an edge that must have been seen for a Partial
MAX_PANES = 4
FACING = 0.5                    # cosine of the angle between the surface's normal and the mean direction of view


class NotFound(Exception):
    """Why there is no Window; the text goes to the operator."""


@dataclass(frozen=True)
class Edge:
    """One edge of a pane, in link_base [m]: the middle of its seen part, unit vector along it (up or to the right), the length seen, the
    scatter of its position (10 % to 90 %) and in how many views it was seen."""
    position: np.ndarray
    direction: np.ndarray
    length: float
    scatter: float
    views: int


@dataclass(frozen=True)
class Partial:
    """What is known of a pane that is not a Window: to look at and to choose the next view, never to touch.

    position, normal: a point of its plane (the middle of what was seen of the pane; for a window the glass, frame_lip behind the
    frame) and the normal towards the robot; spread: how far the views and sides disagree along the normal [m]; edges: the certain
    ones, by side; open: why the other sides are not certain; steps: height of the sides that differ from the plane [m]."""
    kind: str
    position: np.ndarray
    normal: np.ndarray
    spread: float
    edges: dict
    open: dict
    steps: dict

    def __str__(self):
        edges = ", ".join(f"{side} {1000 * e.scatter:.0f} mm" for side, e in self.edges.items()) or "none"
        return (f"{self.kind} pane, partly: edges {edges} (scatter); " + "; ".join(self.open.values()) + f"; plane within "
                f"{1000 * self.spread:.0f} mm" + "".join(f", {side} side {1000 * h:+.0f} mm" for side, h in self.steps.items()))


@dataclass
class View:
    """One picture: class ids and depth [m] (0 = invalid) of the same size, K = fx, fy, cx, cy (the centre of the first pixel is
    0, 0, as in sensor_msgs/CameraInfo), pose R, p of the optical frame (x right, y down, z forward) in link_base."""
    label: np.ndarray
    depth: np.ndarray
    K: tuple
    R: np.ndarray
    p: np.ndarray
    points: dict = field(default_factory=dict)      # "frame" / class id of a surface -> (n, 4): point in link_base, its sigma

    def __post_init__(self):
        self.points["frame"] = self.depth_points(np.isin(self.label, (WINDOW_FRAME, BOARD_FRAME)))
        for c in SURFACE.values():
            self.points[c] = self.depth_points(self.label == c)

    def depth_points(self, mask):
        for _ in range(ERODE):
            inner = np.zeros_like(mask)
            inner[1:-1, 1:-1] = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
            mask = inner
        v, u = np.nonzero(mask & (self.depth > 0))
        pick = np.linspace(0, len(u) - 1, min(len(u), VIEW_POINTS)).astype(int)
        v, u = v[pick], u[pick]
        z = self.depth[v, u].astype(float)
        fx, fy, cx, cy = self.K
        points = np.column_stack([(u - cx) / fx * z, (v - cy) / fy * z, z]) @ self.R.T + self.p
        return np.column_stack([points, DEPTH_NOISE * z ** 2])

    def same_pose(self, other):
        angle = np.arccos(np.clip((np.trace(self.R.T @ other.R) - 1) / 2, -1, 1))
        return np.linalg.norm(self.p - other.p) < SAME_POSE[0] and angle < SAME_POSE[1]


@dataclass
class Plane:
    """Points with normal @ x = offset [m] in link_base; the normal points towards the robot."""
    normal: np.ndarray
    offset: float

    def __post_init__(self):
        if self.offset > 0:                         # link_base must be in front of the plane
            self.normal, self.offset = -self.normal, -self.offset
        up = np.array([0.0, 0.0, 1.0]) - self.normal * self.normal[2]
        if np.linalg.norm(up) < 0.7:
            raise NotFound("the surface found is not upright")
        y = up / np.linalg.norm(up)
        self.axes = np.column_stack([np.cross(y, self.normal), y, self.normal])     # as Window.rotation
        self.origin = self.normal * self.offset

    def shifted(self, distance):
        return Plane(self.normal, self.offset + distance)

    def coordinates(self, points):
        """(n, 3): to the right, up, and in front of the plane."""
        return (points - self.origin) @ self.axes

    def labels(self, view, u, v):
        """Class ids `view` shows at the points u, v of the plane (broadcast), -1 where it does not look."""
        fx, fy, cx, cy = view.K
        A = view.R.T @ np.column_stack([self.axes[:, 0], self.axes[:, 1], self.origin - view.p])    # plane -> optical frame
        A = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]) @ A
        x, y, z = (row[0] * u + row[1] * v + row[2] for row in A)
        h, w = view.label.shape
        ok = z > 0.05
        z = np.where(ok, z, 1.0)
        x, y = x / z, y / z
        ok &= (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2)
        out = np.full(ok.shape, -1, np.int8)
        out[ok] = view.label[np.rint(y[ok]).astype(int), np.rint(x[ok]).astype(int)]
        return out


def fit_plane(points, sigma, what, share=0.5, look=None):
    """Plane through at least `share` of the points: RANSAC, then least squares weighted by the depth noise. look: the direction the
    cameras look on average; planes seen more from the side than FACING (the reveal of the wall) do not count."""
    if len(points) < MIN_POINTS:
        raise NotFound(f"too few depth points on the {what} ({len(points)})")
    rng = np.random.default_rng(0)
    a, b, c = points[rng.integers(len(points), size=(3, 300))]
    normals = np.cross(b - a, c - a)
    length = np.linalg.norm(normals, axis=1)
    good = length > 1e-4                            # the three points must span a real triangle
    normals, a = normals[good] / length[good, None], a[good]
    if look is not None:
        facing = np.abs(normals @ look) > FACING
        normals, a = normals[facing], a[facing]
    if not len(normals):
        raise NotFound(f"no plane through the {what} faces the camera")
    test = rng.integers(len(points), size=1500)
    limit = 0.003 + 2 * sigma
    inliers = np.abs(points[test] @ normals.T - (a * normals).sum(1)) < limit[test, None]
    k = int(np.argmax(inliers.sum(0)))
    normal, offset = normals[k], a[k] @ normals[k]
    for _ in range(4):
        use = np.abs(points @ normal - offset) < limit
        w = 1 / sigma[use] ** 2
        centre = w @ points[use] / w.sum()
        d = (points[use] - centre) * np.sqrt(w)[:, None]
        normal = np.linalg.eigh(d.T @ d)[1][:, 0]
        offset = normal @ centre
    if use.mean() < share:
        raise NotFound(f"the {what} is not flat: only {100 * use.mean():.0f} % of its depth points lie on one plane")
    return Plane(normal, float(offset))


def grow(surface, frame, seed):
    """The rectangle [u0, u1, v0, v1) of cells around the square of SEED cells at seed (v, u) up to the frame, and the sides without a
    frame.

    surface, frame: bool maps (v, u). A side stops at the first line where the frame fills more than half of what was seen of it.
    """
    seen = surface | frame
    n = SEED
    box = [seed[1], seed[1] + n, seed[0], seed[0] + n]
    middle = [seed[1] + n // 2, seed[0] + n // 2]
    missing = []
    for _ in range(20):
        old, missing = list(box), []
        for name, (axis, sign) in SIDES.items():
            lo, hi = box[2 - 2 * axis], box[3 - 2 * axis]           # extent along the edge
            lines = (slice(lo, hi), slice(None)) if axis == 0 else (slice(None), slice(lo, hi))
            known, framed = seen[lines].sum(axis), frame[lines].sum(axis)
            unseen = known < 0.3 * (hi - lo)
            stop = unseen | (framed > 0.5 * known)
            order = np.arange(middle[axis], len(stop)) if sign > 0 else np.arange(middle[axis], -1, -1)
            hit = order[stop[order]]
            end = hit[0] if len(hit) else order[-1]
            if not len(hit) or unseen[end]:
                missing.append(name)
            box[2 * axis + (sign > 0)] = end if sign > 0 else end + 1
        if box == old:
            break
    return box, missing


def find_pane(surface, frame, votes):
    """(box, missing) of grow for the pane that was looked at most: votes = in how many views each cell was surface."""
    n = SEED
    total = np.pad(surface.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    full = total[n:, n:] - total[:-n, n:] - total[n:, :-n] + total[:-n, :-n] > 0.9 * n * n
    if not full.any():
        raise NotFound("too little of the surface seen")
    middle = [np.median(k) - n / 2 for k in np.nonzero(surface)]
    panes = []
    while full.any() and len(panes) < MAX_PANES:
        cells = np.argwhere(full)
        seed = cells[np.argmin(((cells - middle) ** 2).sum(1))]
        (u0, u1, v0, v1), missing = grow(surface, frame, seed)
        panes.append((votes[v0:v1, u0:u1].sum(), len(panes), (u0, u1, v0, v1), missing))
        full[max(v0 - n, 0):v1, max(u0 - n, 0):u1] = False      # no other square that touches this pane
        full[seed[0], seed[1]] = False
    return max(panes)[2:]


def edge_positions(plane, view, surface_id, lip, side, coarse, along):
    """Where the surface ends and the frame begins, along one side: distance outwards from the plane's origin, NaN where this
    view does not show it. coarse: approximate position, along: coordinates along the edge."""
    axis, sign = SIDES[side]
    step = 0.001
    out = coarse + np.arange(-STRIP, STRIP, step)                   # outwards positive
    a, o = along[:, None], sign * out[None]
    label = plane.labels(view, *((o, a) if axis == 0 else (a, o)))
    surface, frame = label == surface_id, (label == WINDOW_FRAME) | (label == BOARD_FRAME)
    before = np.pad(surface.cumsum(1), ((0, 0), (1, 0)))
    after = frame.sum(1, keepdims=True) - np.pad(frame.cumsum(1), ((0, 0), (1, 0)))
    score = before + after                                          # best cut: all surface before it, all frame behind it
    first = score.argmax(1)
    last = score.shape[1] - 1 - score[:, ::-1].argmax(1)
    row = np.arange(len(along))
    ok = ((last - first) * step <= 0.006) & (before[row, first] >= 10) & (after[row, first] >= 5)
    ok &= score[row, first] >= 0.8 * (surface.sum(1) + frame.sum(1))
    seen = out[0] - step / 2 + (first + last) / 2 * step
    camera = plane.coordinates(view.p)
    beyond = sign * camera[axis] - seen                             # camera outside the edge: the frame's lip hides a part
    seen = seen + np.maximum(beyond, 0) * lip / max(camera[2], 0.1)
    return np.where(ok, seen, np.nan)


@dataclass
class Outline:
    """A pane on its plane [m], in the order of SIDES: likely = the most likely edges; inner = the ones to use, on the inner side of
    the scatter of every edge, so that the blade does not reach the frame (both: where the view ended, for a side that is not in
    edges); missing = the sides whose edge no view has reached;
    edges = {side: (scatter, length seen, middle of the seen part, views)}; open = {side: why it is not certain}; inside =
    share of the pane that was seen."""
    likely: list
    inner: list
    missing: list
    edges: dict
    open: dict
    inside: float


def outline(plane, views, kind, lip):
    """The Outline of the pane looked at most. Raises NotFound if there is none."""
    surface_id = SURFACE[kind]
    axis = np.arange(-HALF, HALF, CELL, np.float32) + CELL / 2
    labels = [plane.labels(view, axis[None], axis[:, None]) for view in views]
    n_surface = sum((k == surface_id).astype(np.int8) for k in labels)
    n_frame = sum(((k == WINDOW_FRAME) | (k == BOARD_FRAME)).astype(np.int8) for k in labels)
    surface, frame = (n_surface > 0) & (n_surface >= n_frame), n_frame > n_surface
    box, missing = find_pane(surface, frame, n_surface)
    coarse = dict(zip(SIDES, axis[0] - CELL / 2 + np.array(box) * CELL, strict=True))

    likely, inner, edges = [], [], {}
    not_seen = {side: f"{side} edge of the {kind} not seen yet" for side in missing}
    for side, (a, sign) in SIDES.items():
        likely.append(coarse[side])
        inner.append(coarse[side])
        lo, hi = (coarse["bottom"], coarse["top"]) if a == 0 else (coarse["left"], coarse["right"])
        along = np.arange(lo + 0.02, hi - 0.02, 0.01)
        if len(along) < 5:
            raise NotFound(f"the {kind} is too small")
        if side in missing:
            continue
        found = np.array([edge_positions(plane, view, surface_id, lip, side, sign * coarse[side], along) for view in views])
        known = np.isfinite(found)
        seen = known.any(0)
        if not seen.any():
            not_seen[side] = f"only 0 % of the {side} edge of the {kind} seen"
            continue
        position = np.broadcast_to(along, found.shape)[known] - (lo + hi) / 2
        found = found[known]
        low, middle, high = np.quantile(found, (0.1, 0.5, 0.9))
        near = np.abs(found - middle) < MAX_EDGE_SPREAD         # single wrong pixels do not turn the line
        slope = np.polyfit(position[near], found[near], 1)[0] * (hi - lo)
        likely[-1], inner[-1] = sign * middle, sign * low
        if high - low > MAX_EDGE_SPREAD or abs(slope) > MAX_EDGE_SLOPE:
            not_seen[side] = (f"the {side} edge of the {kind} is not straight, not level, or the views disagree (scatter "
                              f"{1000 * (high - low):.0f} mm, slope {1000 * abs(slope):.0f} mm)")
        else:
            edges[side] = high - low, 0.01 * seen.sum(), along[seen].mean(), int((known.sum(1) >= 5).sum())
            if seen.mean() < MIN_EDGE_SEEN:
                not_seen[side] = f"only {100 * seen.mean():.0f} % of the {side} edge of the {kind} seen"

    u0, u1, v0, v1 = box
    inside = (surface | frame)[v0 + 4:v1 - 4, u0 + 4:u1 - 4].mean()
    return Outline(likely, inner, missing, edges, not_seen, inside)


def outside(points, sides):
    """Distance of points (plane coordinates) outwards from the outline (left, right, bottom, top); negative inside."""
    left, right, bottom, top = sides
    return np.maximum(np.maximum(left - points[:, 0], points[:, 0] - right), np.maximum(bottom - points[:, 1], points[:, 1] - top))


class SurfaceDetector:
    """add() views while the arm stands still, detect() -> (Window or None, text)."""

    def __init__(self, frame_lip=0.015):
        """frame_lip: how far the front of the frame, 4-20 mm from the glass, sticks out of the glass towards the robot [m]."""
        self.frame_lip = frame_lip
        self.views = []

    def reset(self):
        self.views = []

    def add(self, view):
        """Keep the view; a view from the same pose is replaced by the new one."""
        self.views = [v for v in self.views if not v.same_pose(view)][1 - MAX_VIEWS:] + [view]

    def detect(self):
        """The surface seen in all views so far as a Window in link_base, or None; and in words what was found or is missing."""
        window, _, text = self.detect_pane()
        return window, text

    def detect_pane(self):
        """(Window, None, text), or if anything is in doubt (None, Partial or None, the first doubt)."""
        try:
            return self._detect()
        except NotFound as reason:
            return None, None, str(reason)

    def _detect(self):
        pixels = {kind: sum(int((v.label == c).sum()) for v in self.views) for kind, c in SURFACE.items()}
        kind = max(pixels, key=pixels.get)
        if not pixels[kind]:
            raise NotFound("no window or board in view")
        what, source, lip = ("frame", "frame", self.frame_lip) if kind == "window" else ("board", SURFACE[kind], 0.0)
        points = [v.points[source] for v in self.views]
        view_of = np.repeat(np.arange(len(points)), [len(p) for p in points])
        points, sigma = np.split(np.concatenate(points), [3], axis=1)
        # the first plane may contain frames of other things and other levels; the next ones only what surrounds the pane found
        look = np.mean([v.R[:, 2] for v in self.views], axis=0)
        look /= np.linalg.norm(look)
        face = fit_plane(points, sigma[:, 0], what, share=0.2, look=look)
        for _ in range(2):
            pane = outline(face.shifted(-lip), self.views, kind, self.frame_lip)
            face, steps, spread, doubt = self._plane(face, pane, points, sigma[:, 0], view_of, kind, what, look)
        plane = face.shifted(-lip)
        pane = outline(plane, self.views, kind, self.frame_lip)
        self._check_depth(plane, kind, pane.likely)

        doubts = []
        if pane.missing:
            doubts.append(f"{', '.join(pane.missing)} edge of the {kind} not seen yet")
        doubts += [why for side, why in pane.open.items() if side not in pane.missing]
        if not doubts and pane.inside < MIN_INSIDE_SEEN:
            doubts.append(f"only {100 * pane.inside:.0f} % of the {kind} seen")
        if doubt:
            doubts.append(doubt)
        if doubts:
            return None, self._partial(plane, pane, kind, steps, spread), doubts[0]

        sides, xyz = pane.likely, face.coordinates(points)
        out = outside(xyz, sides)
        left, right, bottom, top = pane.inner
        position = plane.origin + plane.axes @ [(left + right) / 2, (bottom + top) / 2, 0]
        window = Window(position, plane.axes, float(right - left), float(top - bottom), "link_base", kind)
        text = (f"{kind}: width {sides[1] - sides[0]:.3f} m, height {sides[3] - sides[2]:.3f} m (compare with a tape measure), of which "
                f"{window.width:.3f} x {window.height:.3f} m are used, centre {position.round(3).tolist()}, {len(self.views)} views agree within "
                f"{1000 * spread:.1f} mm in the distance")
        text += "".join(f"; the {side} side of the frame stands {1000 * h:+.0f} mm against the others (+ = towards the arm)" for side, h in steps.items())
        outer = (out > 0.02) & (out < 0.04)
        if kind == "window" and outer.sum() >= MIN_PART_POINTS:
            text += f"; frame 20-40 mm from the glass: {1000 * np.median(xyz[outer, 2]):+.1f} mm against the part next to it (+ = towards the arm)"
        return window, None, text

    @staticmethod
    def _partial(plane, pane, kind, steps, spread):
        def point(u, v):
            return plane.origin + plane.axes @ [u, v, 0]

        edges = {}
        for (side, (axis, _)), at in zip(SIDES.items(), pane.likely, strict=True):
            if side in pane.edges:
                scatter, length, middle, views = pane.edges[side]
                if length >= MIN_EDGE_LENGTH and views >= MIN_VIEWS:
                    edges[side] = Edge(point(*((at, middle) if axis == 0 else (middle, at))), plane.axes[:, 1 - axis].copy(), float(length),
                                       float(scatter), views)
        left, right, bottom, top = pane.likely
        return Partial(kind, point((left + right) / 2, (bottom + top) / 2), plane.normal.copy(), float(spread), edges, dict(pane.open), steps)

    @staticmethod
    def _plane(face, pane, points, sigma, view_of, kind, what, look):
        """(plane through the frame next to the pane, or through the board; heights of the sides that stand at another level [m]; how
        far the views and sides disagree [m]; why the plane is in doubt, or "").

        The disagreement is the range of the median heights of every half side of the frame, or quarter of the board, in every view.
        A camera that is tilted or shifted on its mount shows here; one median per view would hide it, because the errors of opposite
        sides cancel. If the sides do not agree, one of them may be left out, but only for a clear step that all views see alike.
        """
        left, right, bottom, top = pane.likely
        xyz = face.coordinates(points)
        u, v, out = xyz[:, 0], xyz[:, 1], outside(xyz, pane.likely)
        if kind == "window":
            part = np.argmax([left - u, u - right, bottom - v, v - top], axis=0)
            half = np.where(part < 2, v > (bottom + top) / 2, u > (left + right) / 2)
            use = (out > STRIP_OF_FRAME[0]) & (out < STRIP_OF_FRAME[1])
            use &= ~np.isin(part, [i for i, side in enumerate(SIDES) if side in pane.missing])
        else:
            part, half, use = (u > (left + right) / 2) + 2 * (v > (bottom + top) / 2), np.zeros(len(u), bool), out < -0.01
        points, sigma, view_of, part, half = points[use], sigma[use], view_of[use], part[use], half[use]
        group = 8 * view_of + 2 * part + half
        smallest = MIN_PART_POINTS // 2 if kind == "window" else MIN_PART_POINTS

        def medians(height, of, least):
            result = {}
            for i in np.unique(of):
                h = height[of == i]
                if len(h) >= least:
                    flat = np.abs(h) < 0.01             # leaves out a handle and the inner sides of the frame, but only if ...
                    result[int(i)] = float(np.median(h[flat] if flat.mean() > 0.5 else h))      # ... most of it is not elsewhere
            return result

        def fitted(skip):
            keep = part != skip
            plane = fit_plane(points[keep], sigma[keep], what, look=look)
            heights = medians(plane.coordinates(points[keep])[:, 2], group[keep], smallest)
            if len({i // 8 for i in heights}) < MIN_VIEWS:
                raise NotFound(f"only {len({i // 8 for i in heights})} views show enough of the {what}, {MIN_VIEWS} are needed to check the camera mount")
            return plane, np.ptp(list(heights.values()))

        try:
            plane, spread = fitted(-1)
            if spread <= MAX_VIEW_SPREAD:
                return plane, {}, spread, ""
            doubt = f"the views disagree by {1000 * spread:.1f} mm in the distance of the {kind}: "
        except NotFound as reason:
            plane, spread, doubt = face, np.nan, str(reason)
        sides, tried, there = list(SIDES), [], set(np.unique(part).tolist())
        for skip in there if kind == "window" else ():
            if not ({0, 1} <= there - {skip} or {2, 3} <= there - {skip}) or len(there) < 3:
                continue                                    # two opposite sides must remain, or the plane could tilt freely
            try:
                without, rest = fitted(skip)
            except NotFound:
                continue
            step = medians(without.coordinates(points[part == skip])[:, 2] - np.median(without.coordinates(points[part == skip])[:, 2]),
                           view_of[part == skip], smallest)
            height = float(np.median(without.coordinates(points[part == skip])[:, 2]))
            real = abs(height) >= MIN_STEP and len(step) >= 2 and np.ptp(list(step.values())) <= MAX_VIEW_SPREAD
            tried.append((not (real and rest <= MAX_VIEW_SPREAD), rest, sides[skip], height, without))
        if tried:
            bad, rest, side, height, without = min(tried, key=lambda t: t[:2])
            if not bad:
                return without, {side: height}, rest, ""
            if np.isnan(spread) or rest < 0.6 * spread:     # not good enough to use, but the best description of what was seen
                plane, spread = without, rest
        xyz = plane.coordinates(points)
        steps = {side: float(np.median(xyz[part == i, 2])) for i, side in enumerate(sides) if kind == "window" and (part == i).sum() >= smallest}
        if doubt.endswith(": "):
            doubt += "camera mount not calibrated, wrong depth scale, or a frame that is not flat"
            if steps:
                doubt += " (" + ", ".join(f"{side} {1000 * h:+.0f} mm" for side, h in steps.items()) + ")"
        return plane, {side: h for side, h in steps.items() if abs(h) >= 0.003}, float(spread), doubt

    def _check_depth(self, plane, kind, sides):
        """The segmentation may take a white board for a window or the other way round; the depth shows it."""
        if kind == "window":                        # clear glass has the depth of things behind it, or none
            solid, pixels = 0, 0
            for view in self.views:
                points = view.points[WINDOW_GLASS]
                xyz = plane.coordinates(points[:, :3])
                solid += ((outside(xyz, sides) < -0.01) & (xyz[:, 2] > -0.01 - 2 * points[:, 3])).sum()
                pixels += min(VIEW_POINTS, (view.label == WINDOW_GLASS).sum())
            if solid > 0.3 * pixels:
                raise NotFound("the glass has depth like a solid surface: this looks like a board, not a window")
        else:                                       # too few points: a thin frame, as only boards have it
            xyz = plane.coordinates(np.concatenate([v.points["frame"] for v in self.views])[:, :3])
            out = outside(xyz, sides)
            height = xyz[(out > 0) & (out < 0.04), 2]
            if len(height) >= 100 and not -0.01 < np.median(height) < MAX_LIP:
                raise NotFound(f"the frame is {1000 * np.median(height):.0f} mm in front of the surface: this does not look like a board")


def segment_upright(segment, rgb, R):
    """Class ids of a picture taken with the camera orientation R (optical frame in link_base). segment, the same for a picture as it
    is, gets an upside-down picture turned by 180 deg: the models know windows and boards better that way. Sideways pictures stay as
    they are: turned by 90 deg they only fit in at half the size, which costs more than it helps (measured)."""
    turns = 2 if R[2, 1] > 0 else 0                 # link_base z in the picture points down
    return np.rot90(segment(np.ascontiguousarray(np.rot90(rgb, turns))), turns)


def load_segmentation(path):
    """The ONNX model of cv/ as a function: RGB image (h, w, 3) uint8, 16:9, and the orientation R of its camera in link_base
    -> class ids (360, 640) uint8."""
    import onnxruntime  # only the nodes and evaluations that use a model need it
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return partial(segment_upright, lambda rgb: session.run(None, {name: preprocess(rgb)})[0][0].argmax(0).astype(np.uint8))

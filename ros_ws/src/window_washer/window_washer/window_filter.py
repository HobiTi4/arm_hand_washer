"""Which windows may reach the planner, without ROS: plausibility check, agreement of many noisy results, the window an
operator enters by hand, and a description in words.

Everything here is in link_base: x ahead of the arm, y to the left, z up.
"""
import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from window_washer.window import Window
from window_washer.window_error import axis_angle_matrix

BASE_FRAME = "link_base"
KINDS = ("window", "board")
HISTORY = 100           # an unclear search looks at up to this many recent results, not again and again at a few
HEIGHT_FROM = "from the underside of the arm's base plate, NOT from the floor"
MAX_DRIFT = 0.25        # share of an agree_* limit by which the results may change from the first to the last one


@dataclass(frozen=True)
class WindowLimits:
    """Limits of the window checks; ROS parameters window_<name>, explained in config/poc.yaml."""
    min_size: float = 0.3
    max_size: float = 2.5
    min_distance: float = 0.3
    max_distance: float = 1.5
    max_tilt_deg: float = 20.0
    max_normal_deg: float = 65.0
    max_center_height: float = 0.9
    results: int = 30
    agree_share: float = 0.6
    agree_distance: float = 0.01
    agree_position: float = 0.03
    agree_angle_deg: float = 3.0
    agree_size: float = 0.04
    max_spread: float = 0.003
    max_age: float = 60.0

    def __post_init__(self):
        if self.results < 5 or not 0.5 < self.agree_share <= 1.0:
            raise ValueError("window_results must be at least 5 and window_agree_share above 0.5, up to 1.0")


def angle_deg(cosine):
    return math.degrees(math.acos(min(1.0, max(-1.0, cosine))))


def check_window(window, limits):
    """Why `window` (in link_base) cannot be a surface in front of the arm, or None if it is plausible."""
    if window.kind not in KINDS:
        return f"unknown kind '{window.kind}', must be one of {', '.join(KINDS)}"
    p, R = window.position, window.rotation                    # finite and a rotation: Window refuses anything else
    for name, size in (("width", window.width), ("height", window.height)):
        if not limits.min_size <= size <= limits.max_size:
            return f"{name} {size:.3f} m is outside {limits.min_size}..{limits.max_size} m"
    if abs(p[2]) > limits.max_center_height:
        return (f"the centre is {abs(p[2]):.3f} m {'above' if p[2] > 0 else 'below'} the arm base (limit "
                f"{limits.max_center_height} m); heights count {HEIGHT_FROM}")
    tilt = angle_deg(R[2, 1])
    if tilt > limits.max_tilt_deg:
        return f"its up axis is {tilt:.0f} deg off the vertical (limit {limits.max_tilt_deg:.0f})"
    off = angle_deg(-(R[:, 2] @ p) / max(np.linalg.norm(p), 1e-9))
    if off > limits.max_normal_deg:
        return f"the normal points {off:.0f} deg away from the arm base (limit {limits.max_normal_deg:.0f})"
    distance = -(R[:2, 2] @ p[:2]) / np.hypot(*R[:2, 2])       # horizontal, from the base axis, at the centre height
    if not limits.min_distance <= distance <= limits.max_distance:
        return f"distance {distance:.3f} m is outside {limits.min_distance}..{limits.max_distance} m"
    return None


class WindowFilter:
    """Collects plausible windows until enough of the recent ones agree, then gives their average.

    add() returns None until then; `status` always says in words what is missing or what was found.
    A decision needs at least `results` results not older than `max_age`, of which `agree_share` lie within the agree_*
    limits of one of them. There is none while
    - a second surface shows up so often that the two could be equally frequent (two panes in view): its count must be
      4 sigma below that of a coin toss, n/2 - 2 sqrt(n), i.e. at most 4 of 30, 14 of 60 or 30 of 100 results;
    - the results drift;
    - the agreeing results scatter by more than `max_spread` along the normal (standard deviation): two planes a few mm
      apart, such as the glass and the front of its frame, look like one group otherwise.
    """

    def __init__(self, limits):
        self.limits = limits
        self.results = deque(maxlen=max(HISTORY, limits.results))      # (t, Window)
        self.status = "no results yet"

    def add(self, window, t):
        """Add a window that passed check_window, seen at time `t` [s]. Returns the agreed Window or None."""
        lim = self.limits
        self.results.append((t, window))
        while t - self.results[0][0] > lim.max_age:
            self.results.popleft()
        n = len(self.results)
        if n < lim.results:
            self.status = f"{n} of {lim.results} results collected"
            return None
        windows = [w for _, w in self.results]
        diff = self._differences(windows)
        agree = self._agree(windows, diff)
        ref = int(np.argmax(agree.sum(axis=1)))
        group = agree[ref]
        rest = ~group
        rivals = (agree & rest).sum(axis=1) * rest             # agreeing results outside the group, per result
        second = int(np.argmax(rivals))
        if rivals[second] > n / 2 - 2 * math.sqrt(n):
            self.status = (f"the last {n} results form two groups ({group.sum()} and {rivals[second]}), "
                           f"{1000 * np.linalg.norm(diff[ref, second, :3]):.0f} mm apart: two surfaces in view, or a drift")
            return None
        if group.sum() < math.ceil(lim.agree_share * n - 1e-9):
            self.status = f"only {group.sum()} of the last {n} results agree"
            return None
        d = diff[ref, group]                                   # (k, 8), in the order of arrival
        change = self._drift(d) / self._scale()
        if change.max() > MAX_DRIFT:
            self.status = f"the results of the last {n} drift ({'position' if change[:3].max() > MAX_DRIFT else 'angle or size'})"
            return None
        spread = d.std(axis=0)
        if spread[2] > lim.max_spread:
            self.status = (f"the results scatter by {1000 * spread[2]:.1f} mm along the normal (limit {1000 * lim.max_spread:.1f}): "
                           "two planes close together (glass and frame?) or too much noise")
            return None
        mean = np.median(d, axis=0)
        w = windows[ref]
        turn = np.linalg.norm(mean[3:6])
        rotation = w.rotation @ axis_angle_matrix(mean[3:6], turn) if turn > 1e-12 else w.rotation
        self.status = (f"{group.sum()} of the last {n} results agree, spread: {1000 * spread[2]:.1f} mm in distance, "
                       f"{1000 * np.hypot(*spread[:2]):.1f} mm along the surface, "
                       f"{np.degrees(np.linalg.norm(spread[3:6])):.2f} deg, {1000 * spread[6:].max():.1f} mm in size")
        return replace(w, position=w.position + w.rotation @ mean[:3], rotation=rotation,
                       width=float(w.width + mean[6]), height=float(w.height + mean[7]))

    def _scale(self):
        """The agree_* limit of each column of _differences."""
        lim = self.limits
        return np.array([lim.agree_position] * 2 + [lim.agree_distance] + [np.radians(lim.agree_angle_deg)] * 3
                        + [lim.agree_size] * 2)

    @staticmethod
    def _differences(windows):
        """(n, n, 8): window j relative to window i in the axes of i: shift along width, height and normal [m], rotation
        vector [rad], difference of width and height [m]. (Half a turn between two results would give a zero vector, but
        check_window lets no two such results through.)"""
        p = np.array([w.position for w in windows])
        R = np.array([w.rotation for w in windows])
        size = np.array([[w.width, w.height] for w in windows])
        shift = np.einsum("iba,ijb->ija", R, p[None] - p[:, None])
        rel = np.einsum("iba,jbc->ijac", R, R)
        axis = 0.5 * np.stack([rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0],
                               rel[..., 1, 0] - rel[..., 0, 1]], axis=-1)
        sin = np.linalg.norm(axis, axis=-1, keepdims=True)
        cos = (np.trace(rel, axis1=2, axis2=3)[..., None] - 1) / 2
        rotvec = axis * np.where(sin > 1e-9, np.arctan2(sin, cos) / np.maximum(sin, 1e-9), 1.0)
        return np.concatenate([shift, rotvec, size[None] - size[:, None]], axis=-1)

    def _agree(self, windows, diff):
        """(n, n) bool: result j is within the agree_* limits of result i."""
        lim = self.limits
        kind = np.array([w.kind for w in windows])
        return ((np.hypot(diff[..., 0], diff[..., 1]) <= lim.agree_position) & (np.abs(diff[..., 2]) <= lim.agree_distance)
                & (np.linalg.norm(diff[..., 3:6], axis=-1) <= np.radians(lim.agree_angle_deg))
                & (np.abs(diff[..., 6:]).max(axis=-1) <= lim.agree_size) & (kind[None] == kind[:, None]))

    @staticmethod
    def _drift(d):
        """Change of each column from the first to the last row, by a straight-line fit."""
        k = np.arange(len(d)) - (len(d) - 1) / 2
        return np.abs(k @ d / (k @ k)) * (len(d) - 1)


def window_from_measurements(kind, distance, width, height, center_height, offset_left=0.0, yaw_deg=0.0, tilt_deg=0.0):
    """The Window an operator measured with a tape.

    distance, offset_left, center_height: the centre of the surface ahead of the arm base axis (link_base x), to the left
    of it (y) and above link_base (z) [m]. The surface is turned about its centre: yaw_deg > 0 brings its left edge closer
    to the robot, tilt_deg > 0 its top edge (left and right as seen from the robot).
    """
    facing = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])     # x right, y up, normal towards the robot
    rotation = (axis_angle_matrix([0, 0, 1], math.radians(yaw_deg)) @ facing
                @ axis_angle_matrix([1, 0, 0], math.radians(tilt_deg)))
    return Window(np.array([distance, offset_left, center_height], float), rotation, float(width), float(height),
                  BASE_FRAME, kind)


def describe(window):
    """The window (in link_base) in words, one fact per line, to compare with the real one using a tape measure."""
    def place(p):
        side = "0 m sideways" if abs(p[1]) < 5e-4 else f"{abs(p[1]):.3f} m to the {'LEFT' if p[1] > 0 else 'RIGHT'}"
        return (f"{abs(p[0]):.3f} m {'ahead' if p[0] >= 0 else 'BEHIND'}, {side}, "
                f"{abs(p[2]):.3f} m {'ABOVE' if p[2] >= 0 else 'BELOW'} the base")

    # Which edge is closer is measured along the base axis (x or y) the surface faces: the distance to the base itself would
    # call the right edge closer whenever the surface is further to the left.
    axis = int(np.argmax(np.abs(window.normal[:2])))
    away = -np.sign(window.normal[axis])

    def closer(a, b, name_a, name_b):
        d = away * (b[axis] - a[axis])
        if abs(d) < 5e-4:
            return f"{name_a} and {name_b} edge: equally far"
        near, far = (name_a, name_b) if d > 0 else (name_b, name_a)
        return f"the {near.upper()} edge is {abs(d):.3f} m closer to the robot than the {far} edge"

    bottom_right, bottom_left, top_left, top_right = window.corners()
    return [f"{window.kind.upper()}, {window.width:.3f} m wide, {window.height:.3f} m high",
            f"centre:              {place(window.position)}",
            f"top left corner:     {place(top_left)}",
            f"top right corner:    {place(top_right)}",
            f"bottom left corner:  {place(bottom_left)}",
            f"bottom right corner: {place(bottom_right)}",
            closer((top_left + bottom_left) / 2, (top_right + bottom_right) / 2, "left", "right"),
            closer((top_left + top_right) / 2, (bottom_left + bottom_right) / 2, "top", "bottom"),
            "(ahead = link_base +x, from the axis of joint 1; left and right as seen from the robot)",
            f"HEIGHTS count {HEIGHT_FROM}"]

"""Window -> WipePlan: every lane as one continuous, collision-free, timed joint path (numpy, no ROS).

The arm has 7 joints for a 6-dof TCP pose, so every point of a lane has whole families of joint solutions, and most of
them run into a joint limit or an obstacle further down the lane. Per lane:
 1. IK from many random joint positions, each for a random height of the lane;
 2. every solution is moved within its family away from the joint limits, where most of them turn out to be the same;
    the distinct ones are followed up and down the lane in 2 cm steps for as long as the limits allow (batched);
 3. is_valid (collisions) cuts what is left to the longest valid stretch.
Then one path per lane is chosen: first the wiped height, then little joint motion, distance from the joint limits and
short transfers between the lanes. The chosen paths are timed, solved again exactly for every sample and checked again.
"""
from dataclasses import replace
import math

import numpy as np

from window_washer.strokes import APPROACH_DIST, BLADE_LENGTH, wipe_strokes
from window_washer.wipe_plan import LanePath, WipePlan, lane_name

JOINT_MARGIN = 0.08          # [rad] kept from every joint limit; more is preferred
MAX_JOINT_SPEED = 0.4        # [rad/s] during a lane; the arm's limit is 2.14
MAX_JOINT_ACCEL = 2.0        # [rad/s^2]
APPROACH_SPEED = 0.015       # [m/s] towards and away from the surface
RAMP_TIME = 0.5              # [s] to reach the speed, and to stop
SAMPLE_TIME = 0.05           # [s] between the points of a timed path
CHECK_STEP = 0.005           # [m] between the points of a timed path that are checked for collisions
NODE_STEP = 0.02             # [m] between the points of a lane during the search
MIN_LANE = 0.10              # [m] shorter stretches are not worth wiping
SEEDS = 600                  # random joint positions per lane
START_HEIGHTS = 5            # spread evenly over START_HEIGHTS points of the lane
CANDIDATES = 8               # paths per lane to choose from
WHY_NOT = "out of reach, or something is in the way"         # the search cannot tell the two apart


class PlanningError(RuntimeError):
    """No part of the surface can be wiped from here."""


def plan_wipe(window, is_valid, arm, press_depth, speed, q_ref, approach_dist=APPROACH_DIST):
    """WipePlan for `window` (window.Window in link_base).

    is_valid(q) -> bool: no collision at joint positions q (7,), the blade on the surface not counted; it is called up
    to a few thousand times. arm: kinematics.ArmKinematics. press_depth [m], negative = off the surface (dry run);
    speed [m/s] of the TCP along the lanes; q_ref (7,): where the arm comes from (home_q). approach_dist [m]: see
    strokes.wipe_strokes.
    Raises ValueError for impossible input and PlanningError if no lane can be reached.
    """
    if window.frame_id != "link_base":
        raise ValueError(f"the window must be given in link_base, not in {window.frame_id!r}")
    if not 0 < speed < math.inf:
        raise ValueError(f"impossible speed {speed} m/s")
    rng = np.random.default_rng(0)                          # the same window always gives the same plan
    lanes = [_Lane(window, stroke, speed) for stroke in wipe_strokes(window, press_depth=press_depth, approach_dist=approach_dist)]
    for lane in lanes:
        lane.search(arm, is_valid, rng)
    while True:
        chosen = _choose(lanes, q_ref)
        if not chosen:
            c = window.position
            raise PlanningError(f"no lane of the {window.width:.2f} x {window.height:.2f} m {window.kind} can be reached: its "
                                f"centre is {math.hypot(c[0], c[1]):.2f} m from the arm axis and {c[2]:+.2f} m above the arm base")
        for lane, c in chosen:
            if c.path is None:
                c.path = lane.timed_path(arm, is_valid, c)
                if c.path is None:                          # fails the final check: choose again without it
                    lane.candidates.remove(c)
                    break
        else:
            break
    paths = tuple(replace(c.path, number=lanes.index(lane) + 1, total=len(lanes)) for lane, c in chosen)
    return WipePlan(window, press_depth, paths, coverage(window, paths), tuple(_notes(lanes, dict(chosen))))


def coverage(window, lanes):
    """Share of the surface area under the blade between v_top and v_bottom of the lanes, overlaps counted once. The
    edge margin of the strokes is never wiped, so a complete plan of a 0.8 x 1.0 m window has 0.91."""
    us = np.unique([l.u + s * BLADE_LENGTH / 2 for l in lanes for s in (-1, 1)])
    vs = np.unique([v for l in lanes for v in (l.v_bottom, l.v_top)])
    u, v = np.meshgrid((us[1:] + us[:-1]) / 2, (vs[1:] + vs[:-1]) / 2)
    wiped = np.zeros(u.shape, bool)
    for l in lanes:
        wiped |= (np.abs(u - l.u) < BLADE_LENGTH / 2) & (v > l.v_bottom) & (v < l.v_top)
    return float((wiped * np.outer(np.diff(vs), np.diff(us))).sum() / (window.width * window.height))


class _Candidate:
    """A way to wipe a lane: q (n, 7) at nodes first .. first + n - 1 of the lane, q_approach, q_retract off the surface."""

    def __init__(self, first, q, q_approach, q_retract, margin):
        self.first, self.q, self.q_approach, self.q_retract = first, q, q_approach, q_retract
        steps = np.abs(np.diff(q, axis=0)).max(axis=1)
        self.cost = steps.sum() + 10 * steps.max() + 0.1 / margin                 # ~ radians of joint motion
        self.path = None


class _Lane:
    def __init__(self, window, stroke, speed):
        approach, start, end, _ = stroke
        self.R, self.speed = start.rotation, speed
        self.u, self.v_top = (window.rotation.T @ (start.position - window.position))[:2]
        self.v_bottom = (window.rotation.T @ (end.position - window.position))[1]
        n = 1 + math.ceil((self.v_top - self.v_bottom) / NODE_STEP - 1e-9)
        self.nodes = np.linspace(start.position, end.position, max(n, 2))
        self.v = np.linspace(self.v_top, self.v_bottom, max(n, 2))
        self.off = approach.position - start.position        # from the lane to the approach / retract poses
        self.step = self.v[0] - self.v[1]
        self.min_length = min(MIN_LANE, self.v_top - self.v_bottom) - 1e-9
        self.candidates = []

    # ---- search

    def search(self, arm, is_valid, rng):
        lo, hi = arm.lower + JOINT_MARGIN, arm.upper - JOINT_MARGIN
        inside = lambda q: np.all((q > lo) & (q < hi), axis=1)
        first = np.linspace(0, len(self.nodes) - 1, START_HEIGHTS).round().astype(int)[np.arange(SEEDS) % START_HEIGHTS]
        q, ok = arm.ik(rng.uniform(lo, hi, (SEEDS, 7)), self.nodes[first], self.R)
        q[:, ::2] = (q[:, ::2] + np.pi) % (2 * np.pi) - np.pi                     # joints 1, 3, 5, 7 turn all the way round
        for _ in range(40):                                  # solutions of one family meet: half the calls of is_valid
            first = first[ok]
            q, ok = _centre(arm, q[ok], self.nodes[first], self.R, 0.1)
        ok &= inside(q)
        q, first = q[ok], first[ok]
        new = _distinct(np.column_stack([q, 10 * first]), 0.1)
        q, first = q[new], first[new]
        # followed with and without the push away from the limits: neither is always the better one
        pushes = np.repeat([0.03, 0.01, 0.0], len(q))[:, None]
        tracks = self._follow(arm, np.tile(q, (3, 1)), np.tile(first, 3), inside, pushes)
        tracks = tracks[(np.isfinite(tracks[:, :, 0]).sum(axis=1) - 1) * self.step >= self.min_length]
        length = np.isfinite(tracks[:, :, 0]).sum(axis=1)
        tracks = tracks[np.argsort(-length, kind="stable")]
        for q in tracks[_distinct(tracks, 0.15)]:            # longest first, until nothing better can come
            found = sorted(len(c.q) for c in self.candidates)
            if len(found) >= CANDIDATES and found[-CANDIDATES] >= np.isfinite(q[:, 0]).sum():
                break
            c = self._valid_part(arm, is_valid, q, inside)
            if c is not None:
                self.candidates.append(c)

    def _follow(self, arm, q, first, inside, push):
        """(n, nodes, 7): every q (n, 7), a solution at node `first`, followed up and down the lane; NaN where a joint
        limit or the end of the arm's reach stops it. push (n, 1): see _centre."""
        tracks = np.full((len(q), len(self.nodes), 7), np.nan)
        tracks[np.arange(len(q)), first] = q
        max_step = min(0.25, MAX_JOINT_SPEED * self.step / self.speed)
        # both directions at once: track i goes on from node `at` to node `at + way`
        i, at, way = np.tile(np.arange(len(q)), 2), np.tile(first, 2), np.repeat([1, -1], len(q))
        while True:
            more = (at + way >= 0) & (at + way < len(self.nodes))
            i, at, way = i[more], at[more], way[more]
            if not len(i):
                return tracks
            prev = tracks[i, at]
            at = at + way
            new, ok = _centre(arm, prev, self.nodes[at], self.R, push[i])
            ok &= inside(new) & (np.abs(new - prev).max(axis=1) < max_step)
            i, at, way = i[ok], at[ok], way[ok]
            tracks[i, at] = new[ok]

    def _valid_part(self, arm, is_valid, q, inside):
        """_Candidate with the longest valid stretch of a track q (nodes, 7), or None."""
        on = np.isfinite(q[:, 0])
        q_off = np.full_like(q, np.nan)
        q_off[on], ok = arm.ik(q[on], self.nodes[on] + self.off, self.R)
        off_ok = np.zeros(len(q), bool)
        off_ok[on] = ok & inside(q_off[on])
        on[on] = [is_valid(x) for x in q[on]]
        best = None
        edges = np.flatnonzero(np.diff(np.r_[0, on, 0]))
        for a, b in edges.reshape(-1, 2):                    # stretches of valid nodes a .. b - 1
            ends = lambda k: off_ok[k] and is_valid(q_off[k])                     # the lane can begin / end at node k
            while a < b and not ends(a):
                a += 1
            while a < b and not ends(b - 1):
                b -= 1
            if (b - a - 1) * self.step >= self.min_length and (best is None or b - a > best[1] - best[0]):
                best = a, b
        if best is None:
            return None
        a, b = best
        return _Candidate(a, q[a:b], q_off[a], q_off[b - 1], _margin(arm, q[a:b]))

    # ---- timing

    def timed_path(self, arm, is_valid, c):
        """LanePath of a candidate, or None if the exact path breaks a limit or hits something."""
        last = c.first + len(c.q) - 1
        top, bottom = self.nodes[c.first], self.nodes[last]
        parts = [(top + self.off, top, APPROACH_SPEED, np.array([c.q_approach, c.q[0]])),
                 (top, bottom, self.speed, c.q),
                 (bottom, bottom + self.off, APPROACH_SPEED, np.array([c.q[-1], c.q_retract]))]
        t, s, p, q, wiping = [np.zeros(1)], [np.zeros(1)], [top[None] + self.off], [c.q_approach[None]], [np.zeros(1, bool)]
        for i, (a, b, speed, q_nodes) in enumerate(parts):
            length = np.linalg.norm(b - a)
            if length < 1e-9:                                # dry run far off the surface: there is no approach
                continue
            tk, sk = speed_profile(length, speed)
            t.append(t[-1][-1] + tk[1:]), s.append(s[-1][-1] + sk[1:])
            p.append(a + sk[1:, None] / length * (b - a))
            q.append(_interpolate(q_nodes, sk[1:] / length))
            wiping.append(np.full(len(tk) - 1, i == 1))
        t, s, wiping = np.concatenate(t), np.concatenate(s), np.concatenate(wiping)
        wiping[np.flatnonzero(wiping)[0] - 1] = True         # the sample at press_start itself
        wiping[[0, -1]] = False                              # approach and retract, also if they are the ends of the lane
        q, ok = arm.ik(np.concatenate(q), np.concatenate(p), self.R)
        speeds = np.diff(q, axis=0) / np.diff(t)[:, None]
        accels = np.diff(speeds, axis=0) / np.diff(t)[1:, None]
        if (not ok.all() or _margin(arm, q) < 0.8 * JOINT_MARGIN
                or np.abs(speeds).max() > MAX_JOINT_SPEED or np.abs(accels).max() > MAX_JOINT_ACCEL):
            return None
        check = np.unique(np.r_[np.searchsorted(s, np.arange(0, s[-1], CHECK_STEP)), len(s) - 1])
        if not all(is_valid(x) for x in q[check]):
            return None
        return LanePath(float(self.u), float(self.v[c.first]), float(self.v[last]), t, q, wiping)


def speed_profile(length, speed):
    """Times and travelled distances (n,) of a motion over `length` [m] from rest to rest: constant `speed` with a
    smooth (cosine) start and stop; a short motion is slower instead of having harder ramps."""
    speed = min(speed, length / RAMP_TIME)
    total = length / speed + RAMP_TIME
    t = np.linspace(0, total, 1 + math.ceil(total / SAMPLE_TIME))
    ramp = lambda x: speed * (x / 2 - RAMP_TIME / (2 * np.pi) * np.sin(np.pi * x / RAMP_TIME))
    s = np.where(t < RAMP_TIME, ramp(t), speed * (t - RAMP_TIME / 2))
    s = np.where(t > total - RAMP_TIME, length - ramp(total - t), s)
    return t, s


def _margin(arm, q):
    """Smallest distance [rad] of q (n, 7) from a joint limit."""
    return np.minimum(q - arm.lower, arm.upper - q).min()


def _centre(arm, q, p, R, max_step):
    """q (n, 7) moved to the TCP positions p (within 0.1 mm), and within the free motion of the arm (the TCP pose
    stays) up to max_step [rad] away from the joint limits. Returns (q, converged)."""
    if not len(q):
        return q, np.zeros(0, bool)
    half = (arm.upper - arm.lower) / 2
    x = np.clip((q - arm.lower) / half - 1, -0.98, 0.98)     # -1, 1 at the limits
    push = -0.5 * 2 * x / (1 - x**2) ** 2 / half             # down the slope of sum 1 / (1 - x^2)
    J = arm.fk(q, jacobian=True)[2]
    Jt = J.transpose(0, 2, 1)
    push -= (Jt @ np.linalg.solve(J @ Jt + 1e-6 * np.eye(6), J @ push[:, :, None]))[:, :, 0]
    push *= np.minimum(1.0, max_step / np.maximum(np.abs(push).max(axis=1, keepdims=True), 1e-9))
    return arm.ik(q + push, p, R, iters=6, tol=1e-4, damping=1e-3)


def _distinct(x, tol):
    """Indices of the rows of x (n, ...) without those that stay within `tol` of an earlier one kept (NaN = no value)."""
    kept = []
    for i in range(len(x)):
        d = np.abs(x[kept] - x[i]).reshape(len(kept), x[i].size)
        if not np.any(np.isfinite(d).any(axis=1) & (np.where(np.isfinite(d), d, 0).max(axis=1) < tol)):
            kept.append(i)
    return kept


def _interpolate(q, x):
    """Joint positions at x (0..1) along equally spaced q (n, 7): cubic Hermite, continuous velocity."""
    if len(q) == 2:
        return q[0] + x[:, None] * (q[1] - q[0])
    d = np.gradient(q, axis=0)
    i = np.minimum((x * (len(q) - 1)).astype(int), len(q) - 2)
    f = (x * (len(q) - 1) - i)[:, None]
    return ((1 + 2 * f) * (1 - f) ** 2 * q[i] + f * (1 - f) ** 2 * d[i]
            + f ** 2 * (3 - 2 * f) * q[i + 1] + f ** 2 * (f - 1) * d[i + 1])


def _choose(lanes, q_ref):
    """[(lane, candidate)] of the reachable lanes with the smallest total cost (dynamic programming over the lanes):
    20 rad per 2 cm that are left out + cost of the candidates + joint motion between them."""
    paths = [(0.0, [], np.asarray(q_ref, float))]            # (cost, chosen so far, where the arm is)
    for lane in lanes:
        if lane.candidates:
            paths = [min(((cost + 1000 * (len(lane.nodes) - len(c.q)) * lane.step + c.cost + np.abs(c.q_approach - q).max(),
                           [*chosen, (lane, c)], c.q_retract) for cost, chosen, q in paths), key=lambda x: x[0])
                     for c in lane.candidates]
    return min(paths, key=lambda x: x[0])[1]


def _notes(lanes, chosen):
    for i, lane in enumerate(lanes, 1):
        name = f"{lane_name(i, len(lanes))} (u = {lane.u:+.3f} m)"
        if lane not in chosen:
            yield f"{name}: not wiped, {WHY_NOT}"
            continue
        path = chosen[lane].path
        for part, missing in (("top", lane.v_top - path.v_top), ("bottom", path.v_bottom - lane.v_bottom)):
            if missing > 1e-6:
                yield f"{name}: the {part} {100 * missing:.0f} cm are left out, {WHY_NOT}"

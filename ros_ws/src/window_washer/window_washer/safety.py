"""Safety checks of a wiping run, without ROS: of a motion before it starts (check_plan, check_transfer) and of the
arm while it moves (Watchdog, fed by the safety_monitor node).

Neither replaces the emergency stop or the collision detection of the arm's controller. Collisions with the frame,
the stand or the arm itself are not checked here: the planner and the executor ask MoveIt for that.

Nothing here uses the planner's code: the checks see only the joint paths, and what the TCP does comes from the forward
kinematics of the arm + tool model. All geometry is in link_base. "Depth" is the distance behind the surface.
"""
from collections import deque
from dataclasses import dataclass
import math
import re

import numpy as np

from window_washer.contact_force import JOINTS
from window_washer.strokes import BLADE_LENGTH
from window_washer.topics import BACK_OFF, LANE, MOVING_STATES, SEARCHING, WAIT_CONFIRM, parse_state

# --- joints
JOINT_MARGIN = 0.05           # [rad] kept from every joint limit
JOINT_TURN = math.pi          # MoveIt limits the joints that can turn +-360 deg to +-180 deg
MAX_JOINT_STEP = 0.2          # [rad] between two samples of a path; a lane has 0.08-0.13 per 2 cm, more is a jump
APPROACH_TOL = 1.05           # a plan made for exactly max_approach_speed may exceed it by this factor
# --- geometry
DEPTH_TOL = 0.001             # [m] of a lane's depth: 4 N on the blade
CLEARANCE = 0.01              # [m] closer to the surface than this the blade may touch it (error of the measured plane)
LINK_RADIUS = 0.05            # [m] of the arm around its joint centres
RETREAT_TOL = 0.0002          # [m] of the way straight back from the surface (joints interpolated between the samples)
LANE_TOL = 0.005              # [m] between the path and the lane it claims to wipe
FK_STEP = 0.01                # [rad] the path between two samples is checked in joint steps of at most this
# --- plausible surface (the arm reaches 0.7 m + tool)
SIZE_RANGE = (0.25, 2.5)      # [m] width and height
DISTANCE_RANGE = (0.3, 1.3)   # [m] from the arm base axis to the surface, along its normal
MAX_TILT = math.radians(30)   # of the normal from horizontal
# --- watchdog
SPEED_WINDOW = 0.1            # [s] the measured speed is the mean over this time
CLOCK_STEP = 0.1              # [s] time stamps and reception differ by more: the clock of the stamps was set, ignore them
# The force that counts is the median over this time. A velocity step (a cancel, a path without velocities) makes the
# ESTIMATE jump by up to 350 N for 1-3 ms, i.e. one sample: the median drops it, a low-pass would let it trip the limit.
FORCE_FILTER = 0.1            # [s] ...
FORCE_SAMPLES = 5             # ... and at least so many values, for a low rate
BACK_OFF_MARGIN = 1.1         # the force and the depth at the start of BACK_OFF may be exceeded by this factor
DEPTH_MARGIN = 0.003          # [m] measured depth allowed beyond max_press_depth
JOINT_STATES_TIMEOUT = 0.3    # [s]
FORCE_TIMEOUT = 0.5           # [s] without a force estimate = there is none
TICK = 0.05                   # [s] period of Watchdog.on_tick


@dataclass(frozen=True)
class Limits:
    """The limits of config/poc.yaml, same names and units."""
    max_press_depth: float
    max_tcp_speed: float
    max_approach_speed: float
    max_joint_speed: float
    max_contact_force: float
    max_window_jump: float

    def __post_init__(self):
        for name, value in vars(self).items():
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"limit {name} must be a positive number, not {value}")


class SafetyModel:
    """Forward kinematics and joint limits of the arm + tool from the MuJoCo model (xarm7_tool.xml, link_base = world),
    on purpose not the planner's."""

    def __init__(self, model_path, site="tool_tcp"):
        import mujoco                              # only here: the rest of the module is numpy
        self._mj, self.m = mujoco, mujoco.MjModel.from_xml_path(str(model_path))
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site(site).id
        joints = [self.m.joint(j).id for j in JOINTS]
        self.qadr = self.m.jnt_qposadr[joints]
        self.links = self.m.jnt_bodyid[joints]
        # The rigid parts of the tool that must never touch: corners of the bounding boxes of its collision shapes in
        # the frame of the flange (holder, adapter, camera; not the blade).
        self._mj.mj_kinematics(self.m, self.d)
        flange, box = self.links[-1], np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
        R, corners = self.d.xmat[flange].reshape(3, 3), []
        for g in np.flatnonzero(self.m.geom_contype):
            body = self.m.geom_bodyid[g]
            if body != flange and self.m.body_weldid[body] == flange:
                aabb = self.m.geom_aabb[g]
                p = self.d.geom_xpos[g] + (aabb[:3] + aabb[3:] * box) @ self.d.geom_xmat[g].reshape(3, 3).T
                corners.append((p - self.d.xpos[flange]) @ R)
        self.tool = np.concatenate(corners)
        self.radius = np.r_[np.full(len(self.links), LINK_RADIUS), np.zeros(len(self.tool))]   # of the points of fk()
        self.lower = np.maximum(self.m.jnt_range[joints, 0], -JOINT_TURN)
        self.upper = np.minimum(self.m.jnt_range[joints, 1], JOINT_TURN)

    def fk(self, q):
        """At joints q: TCP position (3,), blade direction (3,) and points of the arm and the rigid tool (n, 3): the
        joint centres, then the corners of the tool. `radius` (n,) says how far the arm reaches around them."""
        self.d.qpos[self.qadr] = q
        self._mj.mj_kinematics(self.m, self.d)
        links = self.d.xpos[self.links]
        tool = links[-1] + self.tool @ self.d.xmat[self.links[-1]].reshape(3, 3).T
        return (self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3)[:, 0].copy(),
                np.vstack([links, tool]))

    def path(self, q):
        """fk() of every row of q (m, 7): arrays (m, 3), (m, 3), (m, n, 3)."""
        return tuple(np.array(a) for a in zip(*(self.fk(row) for row in q), strict=True))


def blade_depth(window, tcp, blade):
    """How far the deepest point of the blade is behind the surface [m]; negative = in front of it. (..., 3) arrays."""
    return -(tcp - window.position) @ window.normal + BLADE_LENGTH / 2 * np.abs(blade @ window.normal)


# ------------------------------------------------------------------------------------------------ before the motion
def check_window(window):
    """Problems of the surface itself: a list of strings, empty = plausible. (Window already refuses impossible data.)"""
    out = []
    if window.frame_id != "link_base":
        out.append(f"window: given in {window.frame_id}, not in link_base")
    for name, size in (("width", window.width), ("height", window.height)):
        if not SIZE_RANGE[0] <= size <= SIZE_RANGE[1]:
            out.append(f"window: {name} {size:.2f} m is outside {SIZE_RANGE[0]}..{SIZE_RANGE[1]} m")
    distance = -window.position @ window.normal
    if distance <= 0:
        out.append("window: the normal does not point towards the robot")
    elif not DISTANCE_RANGE[0] <= distance <= DISTANCE_RANGE[1]:
        out.append(f"window: {distance:.2f} m from the arm axis is outside {DISTANCE_RANGE[0]}..{DISTANCE_RANGE[1]} m")
    if abs(window.normal[2]) > math.sin(MAX_TILT):
        out.append(f"window: tilted by {math.degrees(math.asin(min(abs(window.normal[2]), 1.0))):.0f} deg from vertical")
    return out


def _check_timing(t, q, limits, kin):
    """Problems of a joint path as numbers: shape, time, joint limits, jumps, joint speed."""
    if t.ndim != 1 or len(t) < 2 or q.shape != (len(t), 7):
        return [f"t {t.shape} and q {q.shape} are not (n,) and (n, 7) with n >= 2"]
    if not (np.isfinite(t).all() and np.isfinite(q).all()):
        return ["not finite"]
    dt, dq = np.diff(t), np.abs(np.diff(q, axis=0))
    if abs(t[0]) > 1e-6 or (dt <= 0).any():
        return ["the time does not increase from 0"]
    out = []
    margin = np.minimum(q - kin.lower, kin.upper - q)
    if margin.min() < JOINT_MARGIN:
        i, j = np.unravel_index(margin.argmin(), margin.shape)
        out.append(f"{JOINTS[j]} at {q[i, j]:.3f} rad (t={t[i]:.2f} s) is closer than {JOINT_MARGIN} rad to its limits "
                   f"{kin.lower[j]:.3f}..{kin.upper[j]:.3f}")
    if dq.max() > MAX_JOINT_STEP:
        i, j = np.unravel_index(dq.argmax(), dq.shape)
        out.append(f"{JOINTS[j]} jumps by {dq[i, j]:.2f} rad at t={t[i]:.2f} s")
    speed = dq / dt[:, None]
    if speed.max() > limits.max_joint_speed:
        i, j = np.unravel_index(speed.argmax(), speed.shape)
        out.append(f"{JOINTS[j]} at {speed[i, j]:.2f} rad/s (t={t[i]:.2f} s) is faster than {limits.max_joint_speed} rad/s")
    return out


def _dense(t, q):
    """The path with the points between the samples as the controller interpolates them (linear in the joints)."""
    n = np.maximum(np.ceil(np.abs(np.diff(q, axis=0)).max(axis=1) / FK_STEP).astype(int), 1)
    s = np.r_[np.concatenate([i + np.arange(k) / k for i, k in enumerate(n)]), len(t) - 1.0]
    i = np.arange(len(t))
    return np.interp(s, i, t), np.column_stack([np.interp(s, i, qj) for qj in q.T]), s


def _place(distance):
    return f"{abs(1000 * distance):.0f} mm {'in front of' if distance >= 0 else 'behind'} the surface"


def _check_in_front(window, t, points, kin, clearance):
    """The arm and the rigid parts of the tool stay `clearance` in front of the surface."""
    gap = ((points - window.position) @ window.normal - kin.radius).min(axis=1)
    if gap.min() < clearance:
        return [f"the arm or the tool holder is {_place(gap.min())} at t={t[gap.argmin()]:.2f} s"]
    return []


def _check_speed(t, tcp, limit):
    speed = np.linalg.norm(np.diff(tcp, axis=0), axis=1) / np.diff(t)
    if speed.max() > limit:
        return [f"TCP at {speed.max():.3f} m/s (t={t[speed.argmax()]:.2f} s) is faster than {limit} m/s"]
    return []


def _check_lane(lane, window, press_depth, limits, kin):
    t, q = np.asarray(lane.t, float), np.asarray(lane.q, float)
    wiping = np.asarray(lane.wiping)
    out = _check_timing(t, q, limits, kin)
    if t.shape != wiping.shape or wiping.dtype != bool:
        return out + ["wiping is not one bool per sample"]
    on = np.flatnonzero(wiping)
    if len(on) < 2 or len(on) != on[-1] - on[0] + 1:
        out.append("wiping is not one stretch of the lane")
    if out:
        return out                                                     # the geometry of such a path means nothing
    td, qd, s = _dense(t, q)
    tcp, blade, points = kin.path(qd)
    depth = blade_depth(window, tcp, blade)
    local = (tcp - window.position) @ window.rotation                  # u, v, distance in front of the surface

    out += _check_in_front(window, td, points, kin, 0.0)
    if depth.max() > press_depth + DEPTH_TOL:
        out.append(f"blade {1000 * depth.max():.1f} mm behind the surface at t={td[depth.argmax()]:.2f} s, "
                   f"the plan says {1000 * press_depth:.1f} mm")
    for name, i in (("start", 0), ("end", -1)):
        if depth[i] > -CLEARANCE:
            out.append(f"the {name} is not {1000 * CLEARANCE:.0f} mm off the surface")

    half = np.array([window.width, window.height]) / 2
    ends = np.abs(local[:, :2]) + BLADE_LENGTH / 2 * np.abs(blade @ window.rotation[:, :2])
    over = (ends - half).max(axis=1)
    if over.max() > 0:
        out.append(f"the blade reaches {1000 * over.max():.0f} mm over the edge of the surface at t={td[over.argmax()]:.2f} s")
    wiped = local[(s >= on[0]) & (s <= on[-1])]
    error = np.max([abs(wiped[0, 1] - lane.v_top), abs(wiped[-1, 1] - lane.v_bottom), np.abs(wiped[:, 0] - lane.u).max()])
    if not error <= LANE_TOL:                                          # also true for NaN
        out.append(f"the path is {1000 * error:.0f} mm off the lane u={lane.u:.3f}, v={lane.v_top:.3f}..{lane.v_bottom:.3f}")

    out += _check_speed(td, tcp, limits.max_tcp_speed)
    towards = -np.diff(local[:, 2]) / np.diff(td)
    if towards.max() > limits.max_approach_speed * APPROACH_TOL:
        out.append(f"moves towards the surface at {towards.max():.3f} m/s (t={td[towards.argmax()]:.2f} s), "
                   f"faster than {limits.max_approach_speed} m/s")
    return out


def check_plan(plan, limits, kin):
    """Problems of a WipePlan as a list of strings; empty = it may be executed.

    limits: Limits; kin: SafetyModel. Every lane is checked as the controller will run it (joints interpolated
    linearly between the samples): numbers and time, joint limits, jumps and speeds, TCP and approach speed, press
    depth of the whole blade, blade inside the surface, path = the lane it claims, start and end off the surface.
    Lanes are counted from 0, as in the state LANE.
    """
    out = check_window(plan.window)
    if out:
        return out
    if not math.isfinite(plan.press_depth) or plan.press_depth > limits.max_press_depth:
        out.append(f"press depth {1000 * plan.press_depth:.1f} mm is more than {1000 * limits.max_press_depth:.1f} mm")
    if not plan.lanes:
        out.append("no lanes")
    for i, lane in enumerate(plan.lanes):
        out += [f"lane {i}: {p}" for p in _check_lane(lane, plan.window, plan.press_depth, limits, kin)]
    return out


def check_transfer(t, q, window, limits, kin):
    """Problems of a motion between lanes or to / from home, as check_plan: (n,) seconds, (n, 7) joints.

    The arm and the whole tool have to stay CLEARANCE in front of the surface. MoveIt does not see to that: it lets the
    tool go up to 10 mm behind the surface (scene_objects.PRESS_LIMIT), because the blade has to while wiping.
    """
    t, q = np.asarray(t, float), np.asarray(q, float)
    out = _check_timing(t, q, limits, kin)
    if out:
        return out
    td, qd, _ = _dense(t, q)
    tcp, blade, points = kin.path(qd)
    depth = blade_depth(window, tcp, blade)
    out = _check_in_front(window, td, points, kin, CLEARANCE) + _check_speed(td, tcp, limits.max_tcp_speed)
    if depth.max() > -CLEARANCE:
        out.append(f"the blade is {_place(-depth.max())} at t={td[depth.argmax()]:.2f} s, not {1000 * CLEARANCE:.0f} mm off it")
    return out


def check_retreat(t, q, window, limits, kin):
    """Problems of the motion straight back from the surface after a stop, as check_transfer. It may start with the blade on
    the surface, but it must never go closer to it and has to end CLEARANCE off."""
    t, q = np.asarray(t, float), np.asarray(q, float)
    out = _check_timing(t, q, limits, kin)
    if out:
        return out
    td, qd, _ = _dense(t, q)
    tcp, blade, _ = kin.path(qd)
    depth = blade_depth(window, tcp, blade)
    out = _check_speed(td, tcp, limits.max_tcp_speed)
    if np.max(depth - np.minimum.accumulate(depth)) > RETREAT_TOL:
        out.append("the way back goes towards the surface")
    if depth[-1] > -CLEARANCE:
        out.append(f"it ends {_place(-depth[-1])}")
    return out


# ------------------------------------------------------------------------------------------------ during the motion
class Watchdog:
    """Watches the arm while it may move (topics.MOVING_STATES).

    `alarm` is None or the reason to stop: the first one, kept until the run leaves the moving states. It does not go
    away with its cause: an arm that slowed down because it was stopped has not become safe.

    `now` is time.monotonic() when the message was received. Every time is measured with it: the wall clock, and with it
    the time stamps of the messages, may be set by seconds during a run (WSL does so every 30 s).
    """

    def __init__(self, limits, kin):
        self.limits, self.kin = limits, kin
        self.state = None
        self.press_depth = None            # of the confirmed plan; None = not known
        self._back_off = None              # while the state's detail is BACK_OFF: first force and depth of it
        self.latest_window = None
        self._forceless_ticks = math.inf   # since the last force estimate
        self._reset()

    @property
    def active(self):
        return self.state in MOVING_STATES

    def _reset(self):
        self.alarm = None
        self.window = self.latest_window   # the arm is watched against the surface the run started with
        self.force = 0.0                   # filtered estimate [N]
        self._forces = deque()             # (time, estimate) the median is taken of
        self._q = self._stamp = None       # of the last joint states
        self._silent_ticks = 0
        self._track = deque()              # (now, stamp, TCP position) of the last SPEED_WINDOW

    def raise_alarm(self, reason):
        if self.active and self.alarm is None:
            self.alarm = reason

    def on_state(self, text):
        """Text of a STATE_TOPIC message."""
        was_active, (self.state, detail) = self.active, parse_state(text)
        if self.state == WAIT_CONFIRM:
            depth = re.search(r"press_depth\s*[=:]\s*([-+]?[0-9.]+)", detail)
            self.press_depth = float(depth[1]) if depth else None
        self._back_off = {} if detail == BACK_OFF else None
        if self.active != was_active:
            self._reset()

    def _over(self, name, value, limit):
        """value > limit. An arm that was stopped because of a limit still exceeds it when it goes back from the surface:
        then the value may start above the limit, but not grow."""
        if self._back_off is not None:
            limit = max(limit, BACK_OFF_MARGIN * self._back_off.setdefault(name, value))
        return value > limit

    def on_window(self, window):
        problems = check_window(window)
        if problems:                                                   # never watch against such a surface
            return self.raise_alarm("; ".join(problems))
        self.latest_window = window
        if self.window is None or not self.active or self.state == SEARCHING:
            self.window = window
            return
        jump = np.linalg.norm(window.corners() - self.window.corners(), axis=1).max()
        if jump > self.limits.max_window_jump or window.kind != self.window.kind:
            self.raise_alarm(f"/window changed during the run: a corner moved by {1000 * jump:.0f} mm, "
                             f"{self.window.kind} -> {window.kind}")

    def on_force(self, now, force):
        """Estimated normal force [N]; both signs count, a blade that is pulled is as wrong as one that is pressed."""
        if not math.isfinite(force):
            return
        self._forceless_ticks = 0
        forces = self._forces
        forces.append((now, force))
        while len(forces) > FORCE_SAMPLES and now - forces[0][0] > FORCE_FILTER + 1e-6:
            forces.popleft()
        if len(forces) < FORCE_SAMPLES:
            return
        self.force = float(np.median([f for _, f in forces]))
        if self._over("force", abs(self.force), self.limits.max_contact_force):
            self.raise_alarm(f"contact force {self.force:.0f} N, limit {self.limits.max_contact_force:.0f} N")

    def on_joints(self, now, stamp, q, qd=None):
        """Measured joints (7,) with their time stamp [s] (None if they have none); qd: measured speeds, if known."""
        q, track = np.asarray(q, float), self._track
        if not np.isfinite(q).all() or (stamp is not None and stamp == self._stamp):
            return
        # When the real arm stops answering, xarm_ros2 repeats the last values with new time stamps: a speed, but
        # exactly the same position. That is as good as no joint states.
        if qd is not None and self._q is not None and np.array_equal(q, self._q) and np.abs(qd).max() > 0.02:
            return
        self._q, self._stamp, self._silent_ticks = q, stamp, 0
        if not self.active:
            return
        tcp, blade, _ = self.kin.fk(q)
        track.append((now, now if stamp is None else stamp, tcp))
        while len(track) > 1 and now - track[1][0] >= SPEED_WINDOW - 1e-6:
            track.popleft()
        if self.window is not None:
            depth, limit = blade_depth(self.window, tcp, blade), self.limits.max_press_depth + DEPTH_MARGIN
            if self._over("depth", depth, limit):
                self.raise_alarm(f"blade {1000 * depth:.1f} mm behind the surface, limit {1000 * limit:.1f} mm")
        dt, dt_stamps = now - track[0][0], track[-1][1] - track[0][1]
        if dt >= SPEED_WINDOW - 1e-6:
            if abs(dt_stamps - dt) < CLOCK_STEP:
                dt = max(dt, dt_stamps)                                # the older message may have been received late
            speed = np.linalg.norm(tcp - track[0][2]) / dt
            if speed > self.limits.max_tcp_speed:
                self.raise_alarm(f"TCP at {speed:.3f} m/s, limit {self.limits.max_tcp_speed} m/s")

    def on_tick(self):
        """Call every TICK seconds. The silence is counted in calls, not in time: when this process itself was held up,
        its timer runs before the joint states that waited meanwhile, and they must not count as missing."""
        self._silent_ticks += 1
        self._forceless_ticks += 1
        if self._silent_ticks > round(JOINT_STATES_TIMEOUT / TICK):
            self.raise_alarm(f"no new joint states for {JOINT_STATES_TIMEOUT} s")
        if self.state == LANE and self.contact_run and not self.has_force:
            self.raise_alarm("no force data in a lane that presses on the surface")

    @property
    def contact_run(self):
        """True if the blade is meant to touch the surface. Also if the press depth is not known: the safe side."""
        return self.press_depth is None or self.press_depth >= 0

    @property
    def has_force(self):
        """False = no force estimate arrives: the force limit is not watched. (Silence never counts as 0 N.)"""
        return self._forceless_ticks <= round(FORCE_TIMEOUT / TICK)

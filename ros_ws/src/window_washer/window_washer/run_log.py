"""One wiping run on disk, without ROS: written by run_recorder, read by run_report.py.

A run is a folder with
  run.json      start, result, reasons, plan (press_depth, coverage, notes), window, parameters, events: [t, text] of
                every state and stop message; rewritten on every change
  run.npz       t (n,), stamp (n,), lane (n,), q qd tau (n, 7), tcp_pos (n, 3), tcp_rot (n, 3, 3) in link_base, force_est
                force_true (n,); lane = -1 outside the lanes, NaN where unknown; written at the end
  *.raw         the raw streams (STREAMS) while the run is recorded, rows of float64 with their own time, removed once
                run.npz exists. A killed recorder leaves them behind and load_run reads them, so nothing is lost.
t is seconds from the first state of the run on the steady clock (steady_time), everywhere; `stamp` is the time in the
message, on the wall clock, which can step. The streams are put together by t only at the end: under load the messages of
different topics are handled late and in any order. So a joint sample gets the lane and the force of its own time. Every
sample of the run is kept, also those from the time the arm has to stand still.

The TCP pose is forward kinematics of the measured joints. The blade compliance is not in it: a blade that is pressed
on the surface shows up as a TCP a few mm behind it.
"""
import json
import os
from pathlib import Path
import re

import numpy as np

from window_washer.contact_force import ArmModel
from window_washer.topics import DONE, IDLE, LANE, STOPPED, WAIT_CONFIRM, parse_state
from window_washer.window import Window, matrix_from_quat_xyzw, quat_xyzw_from_matrix

INTERRUPTED = "INTERRUPTED"                # the result of a run whose end was not recorded; else DONE or STOPPED
END_STATES = (DONE, STOPPED, IDLE)
STREAMS = dict(joints=2 + 3 * 7, force_est=2, force_true=2)        # row length: t, stamp, q, qd, tau or t, force
FORCE_MAX_AGE = 0.2                        # [s] an older force value counts as unknown
MAX_LATE = 1.0                             # [s] a message is not handled later than this; more is a step of the clock


def steady_time(stamp, wall_now, steady_now):
    """The steady clock (time.monotonic()) at the moment a message got its wall clock `stamp`; wall_now, steady_now: both
    clocks now, when the message is handled. If the wall clock stepped in between, the stamp says nothing: take now."""
    late = wall_now - stamp
    return steady_now - late if 0.0 <= late < MAX_LATE else steady_now


def states_at(events, t):
    """(state, seconds since it began, lane index or -1), three arrays, at the times t (n,) from the events of run.json."""
    states = [(when, *parse_state(text)) for when, text in events if not text.startswith("/")]
    index = [re.match(r"\d+", detail) if state == LANE else None for _, state, detail in states]
    begin = np.maximum.accumulate([-np.inf, *(when for when, _, _ in states)])
    i = np.searchsorted(begin, t, side="right") - 1            # 0: before the first state
    names = np.array(["", *(state for _, state, _ in states)])
    return names[i], t - begin[i], np.array([-1, *(int(m[0]) if m else -1 for m in index)])[i]


def format_plan(press_depth, coverage, notes=()):
    """Detail of the WAIT_CONFIRM state: "press_depth=-0.0500 coverage=0.873 notes=<note>; <note>"."""
    return f"press_depth={press_depth:.4f} coverage={coverage:.3f} notes={'; '.join(notes)}"


def parse_plan(detail):
    """dict(press_depth, coverage, notes) of a WAIT_CONFIRM detail; None for a number that is not in it."""
    def number(name):
        m = re.search(name + r"\s*[=:]\s*([-+]?[0-9.]+)", detail)
        return float(m[1]) if m else None
    return dict(press_depth=number("press_depth"), coverage=number("coverage"), notes=detail.partition("notes=")[2])


def window_to_dict(window):
    """The same fields as config/window_sim.yaml."""
    return dict(frame_id=window.frame_id, position=np.asarray(window.position, float).tolist(),
                quat_xyzw=quat_xyzw_from_matrix(window.rotation).tolist(), width=float(window.width),
                height=float(window.height), kind=window.kind)


def window_from_dict(d):
    return Window(np.array(d["position"], float), matrix_from_quat_xyzw(d["quat_xyzw"]), d["width"], d["height"],
                  d["frame_id"], d["kind"])


def tcp_poses(q, model):
    """TCP positions (n, 3) and rotations (n, 3, 3) in link_base for joint positions q (n, 7); model: xarm7_tool.xml."""
    arm = ArmModel(model)
    import mujoco
    pos, rot = np.zeros((len(q), 3)), np.zeros((len(q), 3, 3))
    for i, qi in enumerate(q):
        arm.d.qpos[arm.qadr] = qi
        mujoco.mj_kinematics(arm.m, arm.d)
        pos[i], rot[i] = arm.d.site_xpos[arm.site], arm.d.site_xmat[arm.site].reshape(3, 3)
    return pos, rot


class RunWriter:
    """Writes one run into the new folder `folder`. Every row is handed to the operating system at once."""

    def __init__(self, folder, window=None, parameters=None, start=""):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True)
        self.info = dict(start=start, result=None, reasons=[], plan=parse_plan(""), window=window and window_to_dict(window),
                         parameters=parameters or {}, events=[])
        self.raw = {name: open(self.folder / f"{name}.raw", "wb", buffering=0) for name in STREAMS}
        self.save()

    def save(self):
        """Write run.json; call it after a change of `info`."""
        tmp = self.folder / "run.json.tmp"
        tmp.write_text(json.dumps(self.info, indent=1, default=list))
        os.replace(tmp, self.folder / "run.json")

    def add(self, t, q, qd=None, tau=None, stamp=np.nan):
        """One joint sample; q, qd, tau: joint1..joint7, None or NaN = unknown."""
        nan = np.full(7, np.nan)
        row = np.r_[t, stamp, q, nan if qd is None else qd, nan if tau is None else tau]
        self.raw["joints"].write(row.astype(float).tobytes())

    def add_force(self, stream, t, value):
        """One force value; stream: "force_est" or "force_true"."""
        self.raw[stream].write(np.array([t, value], float).tobytes())

    def event(self, t, text):
        """A STATE_TOPIC message, or a note that starts with the name of another topic ("/wipe/stop: ...")."""
        state, detail = parse_state(text)
        if state == WAIT_CONFIRM:
            self.info["plan"] = parse_plan(detail)
        self.info["events"].append([round(t, 3), text])
        self.save()

    def finish(self, result, reasons, model):
        """Write run.npz; model: path of xarm7_tool.xml for the TCP poses."""
        for f in self.raw.values():
            f.close()
        self.info["result"], self.info["reasons"] = result, list(reasons)
        self.save()                        # first: if the rest fails, the result and the raw streams are there
        tmp = self.folder / "run.npz.tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **_from_raw(self.folder, self.info["events"], model))
        os.replace(tmp, self.folder / "run.npz")
        for name in STREAMS:
            (self.folder / f"{name}.raw").unlink()


def _rows(folder, stream):
    """The rows of a raw stream in the order of their time."""
    x, width = np.fromfile(folder / f"{stream}.raw"), STREAMS[stream]
    x = x[:len(x) // width * width].reshape(-1, width)         # a kill can cut the last row
    return x[np.argsort(x[:, 0], kind="stable")]


def _from_raw(folder, events, model):
    x = _rows(folder, "joints")
    t, q = x[:, 0], x[:, 2:9]
    pos, rot = tcp_poses(q, model)
    data = dict(t=t, stamp=x[:, 1], lane=states_at(events, t)[2], q=q, qd=x[:, 9:16], tau=x[:, 16:23], tcp_pos=pos, tcp_rot=rot)
    for name in ("force_est", "force_true"):
        f = np.vstack([[-np.inf, np.nan], _rows(folder, name)])
        last = np.searchsorted(f[:, 0], t, side="right") - 1
        data[name] = np.where(t - f[last, 0] < FORCE_MAX_AGE, f[last, 1], np.nan)
    return data


def load_run(folder, model):
    """(info dict of run.json, dict of the run.npz arrays); model as in RunWriter.finish, for a run that was cut off."""
    folder = Path(folder)
    info = json.loads((folder / "run.json").read_text())
    if (folder / "run.npz").exists():
        with np.load(folder / "run.npz") as f:
            data = dict(f)
    else:
        data = _from_raw(folder, info["events"], model)
    if info["result"] is None:
        info["result"], info["reasons"] = INTERRUPTED, ["the recorder died during the run"]
    return info, data

"""One wiping run on disk, without ROS: written by run_recorder, read by run_report.py.

A run is a folder with
  run.json      start, result, reasons, press_depth, parameters, window, events ([t, text]); rewritten on every change
  run.npz       t (n,), q qd tau (n, 7), tcp_pos (n, 3), tcp_rot (n, 3, 3) in link_base, force_est force_true (n,);
                NaN where unknown; written at the end
  samples.raw   the samples while the run is recorded, one row of float64 each, removed once run.npz exists. A killed
                recorder leaves this file behind and load_run reads it, so nothing is lost.

The TCP pose is forward kinematics of the measured joints. The blade compliance is not in it: a blade that is pressed
on the surface shows up as a TCP a few mm behind it.
"""
import json
import os
from pathlib import Path

import numpy as np

from window_washer.contact_force import ArmModel
from window_washer.window import Window, matrix_from_quat_xyzw, quat_xyzw_from_matrix

RECORDING = "recording"                    # `result` until the run is finished; what a killed recorder leaves behind
# STATE_TOPIC texts are "<word>" or "<word>: <detail>". The arm may move in every state except these.
IDLE_STATES = ("", "idle", "waiting", "ready", "searching", "planning", "planned")      # before the run
END_STATES = ("done", "stopped", "failed")                                              # after it; the detail is the reason
ROW = 1 + 3 * 7 + 2                        # t, q, qd, tau, force_est, force_true


def state_word(state):
    return state.split(":", 1)[0].strip().lower()


def is_active(state):
    """True if a run is going on in this STATE_TOPIC text. An unknown word counts as a run: rather record too much."""
    return state_word(state) not in IDLE_STATES + END_STATES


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
    """Writes one run into the new folder `folder`. Every sample is handed to the operating system at once."""

    def __init__(self, folder, press_depth, parameters=None, window=None, start=""):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True)
        self.info = dict(start=start, result=RECORDING, reasons=[], press_depth=float(press_depth),
                         parameters=parameters or {}, window=window and window_to_dict(window), events=[])
        self.t = 0.0                       # time of the newest sample
        self.raw = open(self.folder / "samples.raw", "wb", buffering=0)
        self._save_info()

    def _save_info(self):
        tmp = self.folder / "run.json.tmp"
        tmp.write_text(json.dumps(self.info, indent=1, default=list))
        os.replace(tmp, self.folder / "run.json")

    def set_window(self, window):
        self.info["window"] = window_to_dict(window)
        self._save_info()

    def add(self, t, q, qd=None, tau=None, force_est=np.nan, force_true=np.nan):
        """One sample: t [s] from the start of the run, joint1..joint7; None or NaN = unknown."""
        nan = np.full(7, np.nan)
        row = np.r_[t, q, nan if qd is None else qd, nan if tau is None else tau, force_est, force_true]
        self.raw.write(row.astype(float).tobytes())
        self.t = t

    def event(self, text):
        """Something happened now: a new state, a stop."""
        self.info["events"].append([round(self.t, 3), text])
        self._save_info()

    def finish(self, result, reasons, model):
        """Write run.npz; model: path of xarm7_tool.xml for the TCP poses."""
        self.raw.close()
        self.info["result"], self.info["reasons"] = result, list(reasons)
        self._save_info()                  # first: if the rest fails, the result and the raw samples are there
        tmp = self.folder / "run.npz.tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **_read_raw(self.folder / "samples.raw", model))
        os.replace(tmp, self.folder / "run.npz")
        (self.folder / "samples.raw").unlink()


def _read_raw(path, model):
    x = np.fromfile(path)
    x = x[:len(x) // ROW * ROW].reshape(-1, ROW)               # a kill can cut the last row
    q = x[:, 1:8]
    pos, rot = tcp_poses(q, model)
    return dict(t=x[:, 0], q=q, qd=x[:, 8:15], tau=x[:, 15:22], tcp_pos=pos, tcp_rot=rot, force_est=x[:, 22],
                force_true=x[:, 23])


def load_run(folder, model):
    """(info dict of run.json, dict of the run.npz arrays); model as in RunWriter.finish, for a run that was cut off."""
    folder = Path(folder)
    info = json.loads((folder / "run.json").read_text())
    if (folder / "run.npz").exists():
        with np.load(folder / "run.npz") as f:
            data = dict(f)
    else:
        data = _read_raw(folder / "samples.raw", model)
    if info["result"] == RECORDING:
        info["result"], info["reasons"] = "interrupted", ["the recorder died during the run"]
    return info, data

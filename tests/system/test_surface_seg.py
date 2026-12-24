"""The committed segmentation model on freshly rendered synthetic pictures: file, preprocessing and class order fit together."""
import ctypes.util
import os
import subprocess
import sys

import classes
import evaluate
import numpy as np
import pytest
from conftest import ROOT

pytest.importorskip("onnxruntime")
MODEL = ROOT / "ros_ws/src/window_washer/models/surface_seg.onnx"


def test_input_and_output_are_as_documented():
    import onnxruntime
    session = onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    (i,), (o,) = session.get_inputs(), session.get_outputs()
    assert (i.name, i.shape, i.type) == ("image", [1, 3, classes.HEIGHT, classes.WIDTH], "tensor(float)")
    assert (o.name, o.shape, o.type) == ("logits", [1, len(classes.NAMES), classes.HEIGHT, classes.WIDTH], "tensor(float)")


@pytest.mark.skipif(ctypes.util.find_library("EGL") is None, reason="no EGL to render with")
def test_model_finds_windows_and_boards_at_any_roll(tmp_path):
    env = {**os.environ, "MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1"}
    subprocess.run([sys.executable, ROOT / "cv/synth.py", "--split", "test", "--n", "12", "--workers", "2", "--out", tmp_path], check=True,
                   env=env, timeout=120)
    rows = evaluate.load(tmp_path, ".", "test")
    views = [(roll, close) for roll in (0, 63, 180) for close in (False, True)] * 2
    exact, _ = evaluate.measure(evaluate.onnx_predictor(MODEL, threads=2), rows, views)
    ious = dict(zip(classes.NAMES, evaluate.iou(exact).round(2).tolist(), strict=True))
    print(ious)
    assert np.nanmin([ious["window_glass"], ious["board_surface"]]) > 0.7, ious

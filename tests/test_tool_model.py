"""xArm7 + printed squeegee models: they load, the TCP is in place, URDF and MJCF agree."""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

SIM = Path(__file__).resolve().parents[1] / "sim" / "xarm7_window_head"
sys.path.insert(0, str(SIM / "scripts"))
import generate  # noqa: E402


def test_scene_working_pose_touches_only_glass():
    m = mujoco.MjModel.from_xml_path(str(SIM / "mjcf" / "scene_window.xml"))
    d = mujoco.MjData(m)
    # pose from render_preview.py: rubber edge on the glass at 1.30 m (in the zero pose the blade hits the stand)
    d.qpos[:7] = [3.142, 1.624, 0.0, 0.132, 0.0, 0.69, 1.571]
    mujoco.mj_forward(m, d)
    pairs = {(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact[:d.ncon]}
    assert all("glass" in p for p in pairs), pairs
    assert 0.1 < m.body("tool").subtreemass[0] < 0.8


def test_tcp_geometry():
    p, R = generate.tool_geometry()["tcp"]
    # rubber edge ~0.43 m from the flange (adapter + holder), blade tilted ~35° from the flange axis
    assert 0.42 < np.linalg.norm(p) < 0.46
    assert math.degrees(math.acos(R[2, 2])) == pytest.approx(35.0, abs=1.0)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)


def test_urdf_tcp_matches_mjcf():
    m = mujoco.MjModel.from_xml_path(str(SIM / "mjcf" / "xarm7_tool.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tool = m.body("tool").id
    R_tool = d.xmat[tool].reshape(3, 3)
    p_mj = R_tool.T @ (d.site_xpos[m.site("tool_tcp").id] - d.xpos[tool])
    j = ET.parse(SIM / "urdf" / "xarm7_tool.urdf").getroot().find("joint[@name='tool_tcp_joint']/origin")
    p_urdf = np.array([float(v) for v in j.get("xyz").split()])
    assert np.allclose(p_mj, p_urdf, atol=1e-5)


def test_camera_mounts_on_any_link():
    for link in ("link_base", "link3", "link7"):
        cam = dict(generate.CAMERA, link=link, pos=(0, 0.06, 0.05), rpy=(0, 0, 0))
        mj = generate.build_scene(c=cam)
        mj.find("compiler").set("meshdir", str(SIM / "meshes"))
        m = mujoco.MjModel.from_xml_string(ET.tostring(mj, encoding="unicode"))
        assert m.body(m.body("camera_link").parentid[0]).name == link
        assert m.camera("depth_camera").fovy[0] == pytest.approx(generate.CAMERA["depth_fov_deg"][1])

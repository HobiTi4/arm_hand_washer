#!/usr/bin/env python3
"""
Generate URDF + MuJoCo MJCF for: UFactory xArm7 + printed squeegee tool.

Tool (STL in mm, ../meshes/tool/):
    adapter.stl    120 mm printed adapter bolted to the flange (63 mm disk, 6 holes on PCD 50), the holder sits
                   on its far face
    tool.stl       holder: disk on the adapter (6 x M6 holes on PCD 50), stem coaxial with
                   the flange, inclined fork at the far end
    cronstain.stl  squeegee clamp: sits inside the holder fork (2 x M5, x = +-30 mm); the channel of a
                   25 cm household squeegee slides into it, the rubber sticks out between the jaws
The rubber edge ends up ~0.43 m from the flange and is tilted 35 deg from the flange axis.

Arm kinematics / inertias come from the xArm7 URDF (_source_arm_subtree.urdf).
Masses and rubber dimensions are PLACEHOLDERS. Edit TOOL below and re-run:
    python3 generate.py
Outputs:
    ../urdf/xarm7_tool.urdf
    ../mjcf/xarm7_tool.xml      (robot only, base at origin)
    ../mjcf/scene_window.xml    (robot on a stand in front of a window)
    ../mjcf/scene_board.xml     (the same robot in front of a whiteboard)
    ros_ws/src/window_washer_description/meshes/tool_assembly.stl   (whole tool, flange frame, metres)
    ros_ws/src/window_washer_description/config/tool.yaml          (TCP + mass for xarm_ros2 add_other_geometry)
    ros_ws/src/window_washer_description/config/window_sim.yaml    (the scene's window, ground truth)
    ros_ws/src/window_washer_description/config/scene_sim.yaml     (window frame, sill, stand: MoveIt collision objects)
    ros_ws/src/window_washer_description/config/board_sim.yaml, board_scene.yaml   (the same two files for the whiteboard)
Scenes of any other size, distance and height: make_scene.py.
"""
import os, math
import numpy as np
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "_source_arm_subtree.urdf")
OUT = os.path.dirname(HERE)
MESH_TOOL = os.path.join(OUT, "meshes", "tool")
ROS_DESC = os.path.join(OUT, "..", "..", "ros_ws", "src", "window_washer_description")

# --------------------------------------------------------------------------------------
# Tool parameters. STL frame: holder disk normal (out of the tool, towards the flange) is A_STL,
# the holder ends in a fork (gap y -0.5..15.5 mm) that takes the clamp, the clamp is 100 mm long along STL x.
# --------------------------------------------------------------------------------------
TOOL = dict(
    scale=0.001,                          # STL units -> m
    yaw_deg=0.0,                          # tool rotation about the flange axis (6 bolt positions, 60 deg apart)
    m_adapter=0.20,                       # [kg] printed, ~400 cm3 solid volume; placeholder until weighed
    m_holder=0.15, m_clamp=0.04,          # [kg] PETG with partial infill
    # both STLs come from one CAD assembly: the clamp (y 0..15) sits in the holder fork (gap y -0.5..15.5),
    # bolted through the holes at x = +-30, z = 20 - no shift needed
    clamp_shift_stl=(0.0, 0.0, 0.0),
    # blade: metal channel + replaceable rubber of a 25 cm household squeegee with the handle removed,
    # held in the middle by the clamp (clamp STL frame: slot centre y = 7.5, jaws open at z = 0)
    blade_length=0.250, m_channel=0.07, m_rubber=0.02,
    channel_thickness=0.006, channel_in_slot=0.010, channel_out=0.008,   # channel: inside the jaws / below them
    rubber_thickness=0.004, rubber_stickout=0.008,                        # rubber below the channel
    # passive compliance of the blade (MJCF only): rubber + printed stem bending, as a slide along the tcp z.
    # A rigid blade chatters (stick-slip) while sliding; the force is estimated from motor currents only,
    # so the even contact force has to come from this compliance.
    compliance=True, compliance_stiffness=4000.0, compliance_damping=20.0, compliance_range=0.010,
)
A_STL = np.array([0.0, 0.574132, 0.818763])  # holder disk normal / stem axis in STL frame (fitted to the disk face)
TOOL_MESHES = {"tool_adapter": "adapter.stl", "tool_holder": "tool.stl", "tool_clamp": "cronstain.stl"}
# Depth camera. camera_link frame (ROS convention): x along the optical axis, y left, z up.
# `link` is the arm link it is bolted to (link_base, link1..link7, None = not mounted); `pos` / `rpy` in that link's
# frame. rpy=None on link7 aims it along the blade (tool_tcp z) with the image horizontal along the blade.
# Mounted on link7 (turns with the tool), as on the real arm: a bracket on the flange holds it ~92 mm off the
# flange axis, on the flange -y side (the side of the blade edge), its front ~9 mm past the flange face, looking
# along the flange axis (flange z) with the image horizontal along the blade (flange x).
CAMERA = dict(
    model="RealSense D435i",
    size=(0.025, 0.090, 0.025), mass=0.072,       # body along x / y / z [m], [kg]
    depth_fov_deg=(87.0, 58.0),                   # depth stream, horizontal x vertical
    depth_range=(0.28, 3.0),                      # usable depth [m]
    # camera x = flange z, camera y = flange -x, camera z (up) = flange -y
    link="link7", pos=(0.0, -0.092, 0.009), rpy=(math.pi / 2, -math.pi / 2, 0.0),
)
# Torque limits used instead of the URDF efforts
TAU_LIMIT = [80, 80, 60, 48, 42, 24, 18]

# Scene parameters (world frame, metres). "glass" is the surface to wipe, also on a board.
SCENE = dict(
    kind="window",               # "window" or "board", as window_washer_msgs/Window
    base_pos=(0.0, 0.0, 1.00),   # xArm link_base on top of a stand / robot column
    glass_x=0.75,                # distance from base axis to glass surface (closer: the wrist hits the base)
    glass_w=0.80, glass_h=1.00,  # visible glass
    glass_bottom=0.95,           # glass bottom edge height above floor
    frame_w=0.05, frame_depth=0.06,
    frame_lip=0.015,             # how far the frame sticks out of the glass plane towards the robot
    glass_thickness=0.006,
    sill_depth=0.24, sill_thickness=0.03,  # sill under the frame, back face flush with the frame's back
    sill_overhang=0.05,          # sill extends this far past the frame on each side
    stand_xy=0.30,               # square stand under link_base, from the floor up to base_pos z
    offset_y=0.0,                # centre of the surface to the left of the base axis, seen from the robot
    yaw_deg=0.0, tilt_deg=0.0,   # surface turned about its centre: > 0 brings its left / top edge closer to the robot
)
# Whiteboard on a wall: opaque, thin aluminium frame, marker tray instead of the sill. 1.2 x 0.9 m is a common size and
# the arm reaches all of it from here.
BOARD = dict(
    SCENE, kind="board", glass_w=1.20, glass_h=0.90,
    frame_w=0.02, frame_depth=0.025, frame_lip=0.010, glass_thickness=0.015,    # frame and board end at the wall
    sill_depth=0.095, sill_thickness=0.03, sill_overhang=0.0,                   # tray: 8 cm in front of the surface
    wall_margin=2.0, wall_thickness=0.10,                                       # wall behind, this far past the frame
)

# --------------------------------------------------------------------------------------
def rpy2R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                     [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                     [-sp,   cp*sr,            cp*cr]])

def R2quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([w, (R[2, 1]-R[1, 2])/(4*w), (R[0, 2]-R[2, 0])/(4*w), (R[1, 0]-R[0, 1])/(4*w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i+1) % 3, (i+2) % 3
    s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4); q[i+1] = s/4; q[0] = (R[k, j]-R[j, k])/s
    q[j+1] = (R[j, i]+R[i, j])/s; q[k+1] = (R[k, i]+R[i, k])/s
    return q

def R_to_rpy(R):
    p = -math.asin(max(-1, min(1, R[2, 0])))
    if abs(math.cos(p)) > 1e-6:
        r = math.atan2(R[2, 1], R[2, 2]); y = math.atan2(R[1, 0], R[0, 0])
    else:
        r = math.atan2(-R[1, 2], R[1, 1]); y = 0.0
    return (r, p, y)

def fmt(v, n=6):
    return " ".join(f"{float(x):.{n}g}" for x in v)

def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

# --------------------------------------------------------------------------------------
# Tool geometry in the flange frame (z out of the flange)
# --------------------------------------------------------------------------------------
def load_stl(path):
    """Binary STL -> (n, 3, 3) triangles."""
    d = open(path, "rb").read()
    n = int.from_bytes(d[80:84], "little")
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(d[84:84 + 50 * n], dtype=rec)["v"].astype(float)

def mesh_inertia(tri, mass):
    """COM and inertia tensor about the COM of a closed triangle mesh with uniform density."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v6 = np.einsum("ij,ij->i", a, np.cross(b, c))            # 6 * signed tetra volume (origin, a, b, c)
    vol = v6.sum() / 6
    com = ((a + b + c) * (v6 / 24 / vol)[:, None]).sum(0)
    s = a + b + c
    # int x x^T dV over a tetra with one vertex at the origin: V/20 * (aa^T + bb^T + cc^T + ss^T)
    M = sum(np.einsum("i,ij,ik->jk", v6 / 120 / vol * mass, p, p) for p in (a, b, c, s))
    Mc = M - mass * np.outer(com, com)
    return com, np.trace(Mc) * np.eye(3) - Mc

def box_inertia(m, s):
    a, b, c = s
    return m/12*np.diag([b*b+c*c, a*a+c*c, a*a+b*b])

def combine(parts):
    """parts: (mass, com, inertia about com) in one frame -> total mass, com, inertia about com."""
    M = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / M
    I = sum(Ic + m * (np.dot(c - com, c - com) * np.eye(3) - np.outer(c - com, c - com)) for m, c, Ic in parts)
    return M, com, I

def tool_geometry(t=TOOL):
    """Everything of the tool in the flange frame [m]:
    visuals  [(mesh, pos, R, rgba)]                 STL mesh placements (meshes stay in mm, scaled on load)
    cols     [(name, type, size, pos, R, part)]     collision primitives; box size = full extents,
                                                    cylinder size = (radius, length); part 'fixed' | 'blade'
    fixed / blade  (mass, com, inertia)             inertials of the rigid tool and the (compliant) rubber
    tcp      (pos, R)                               centre of the rubber edge; x along the blade, z into the glass
    """
    k = t["scale"]
    # adapter: its disk face (STL x min) on the flange, axis along STL x; STL y along the blade (flange x)
    adapter = load_stl(os.path.join(MESH_TOOL, TOOL_MESHES["tool_adapter"]))
    a_lo, a_hi = adapter.reshape(-1, 3).min(0), adapter.reshape(-1, 3).max(0)
    a_org = np.array([a_lo[0], (a_lo[1] + a_hi[1]) / 2, (a_lo[2] + a_hi[2]) / 2])   # centre of the flange face
    Ra = np.column_stack([[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]])                    # STL x, y, z -> flange z, x, y
    off = np.array([0, 0, (a_hi[0] - a_lo[0]) * k])          # the holder disk sits on the adapter's far face
    holder = load_stl(os.path.join(MESH_TOOL, TOOL_MESHES["tool_holder"]))
    v = holder.reshape(-1, 3)
    face = v[v @ A_STL > (v @ A_STL).max() - 0.3].mean(0)    # centre of the holder disk face (on the adapter)
    # STL -> flange: z_f = -A_STL (the tool grows out of the flange), x_f = STL x (along the blade)
    x_f = np.array([1.0, 0, 0]); z_f = -A_STL
    R = Rz(math.radians(t["yaw_deg"])) @ np.vstack([x_f, np.cross(z_f, x_f), z_f])
    to_f = lambda p_stl: R @ (np.asarray(p_stl, float) - face) * k + off   # point, STL mm -> flange m
    shift = np.array(t["clamp_shift_stl"], float)
    clamp = load_stl(os.path.join(MESH_TOOL, TOOL_MESHES["tool_clamp"])) + shift

    visuals = [("tool_adapter", -Ra @ a_org * k, Ra, (0.92, 0.92, 0.9, 1)),
               ("tool_holder", to_f([0, 0, 0]), R, (0.85, 0.55, 0.15, 1)),
               ("tool_clamp", to_f(shift), R, (0.3, 0.3, 0.33, 1))]
    com, I = mesh_inertia((adapter - a_org) * k, t["m_adapter"])
    fixed = [(t["m_adapter"], Ra @ com, Ra @ I @ Ra.T)]
    for tri, m in ((holder, t["m_holder"]), (clamp, t["m_clamp"])):
        com, I = mesh_inertia((tri - face) * k, m)
        fixed.append((m, R @ com + off, R @ I @ R.T))

    def box(name, lo, hi, part="fixed"):                     # axis-aligned box in STL frame [mm]
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        return (name, "box", tuple((hi - lo) * k), to_f((lo + hi) / 2), R, part)
    I3 = np.eye(3)
    cols = [("adapter", "box", tuple((a_hi - a_lo) * k), Ra @ ((a_lo + a_hi) / 2 - a_org) * k, Ra, "fixed"),
            ("disk", "cylinder", (0.0315, 0.030), off + [0, 0, 0.015], I3, "fixed"),
            ("stem", "cylinder", (0.020, 0.170), off + [0, 0, 0.030 + 0.085], I3, "fixed"),
            box("plate", (-37.5, -5.0, 13.8), (38.1, 18.5, 56.7)),
            box("base", (-25.0, -5.0, 54.0), (25.0, 53.0, 94.0)),
            box("clamp", shift + (-50, 0, 0), shift + (50, 15, 35))]
    # blade (y = 7.5 in the clamp): channel from channel_in_slot inside the jaws to channel_out below them, rubber below
    L, ct, ci, co, rt, ro = (t[n] / k for n in ("blade_length", "channel_thickness", "channel_in_slot", "channel_out",
                                                 "rubber_thickness", "rubber_stickout"))
    cols += [box("channel", shift + (-L/2, 7.5 - ct/2, -co), shift + (L/2, 7.5 + ct/2, ci), "blade"),
             box("rubber", shift + (-L/2, 7.5 - rt/2, -co - ro), shift + (L/2, 7.5 + rt/2, -co), "blade")]
    blade = combine([(m, c[3], R @ box_inertia(m, c[2]) @ R.T) for m, c in zip((t["m_channel"], t["m_rubber"]), cols[-2:], strict=True)])
    # tcp: centre of the rubber edge; z = direction the rubber sticks out (-z of the clamp), x along the blade
    tcp_z = R @ np.array([0, 0, -1.0]); tcp_x = R @ np.array([1.0, 0, 0])
    tcp = (to_f(shift + (0, 7.5, -co - ro)), np.column_stack([tcp_x, np.cross(tcp_z, tcp_x), tcp_z]))
    return dict(visuals=visuals, cols=cols, fixed=combine(fixed), blade=blade, tcp=tcp)

def camera_pose(c=CAMERA):
    """camera_link position and orientation in the frame of c["link"]."""
    if c["rpy"] is not None:
        return np.asarray(c["pos"], float), rpy2R(*c["rpy"])
    if c["link"] != "link7":
        raise ValueError("rpy=None (aim along the blade) only works for a camera on link7")
    x = tool_geometry()["tcp"][1][:, 2]           # along the blade direction
    y = np.array([1.0, 0, 0])                     # flange x = along the blade edge
    return np.asarray(c["pos"], float), np.column_stack([x, y, np.cross(x, y)])

# --------------------------------------------------------------------------------------
# Read arm chain from the xArm7 URDF (link_base .. link7)
# --------------------------------------------------------------------------------------
def read_arm():
    root = ET.parse(SRC).getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    joints = {j.get("name"): j for j in root.findall("joint")}
    return root, links, joints

ARM_LINKS = ["link_base"] + [f"link{i}" for i in range(1, 8)]
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]

def origin(e):
    o = e.find("origin") if e is not None else None
    if o is None: return np.zeros(3), np.zeros(3)
    return (np.array([float(v) for v in o.get("xyz", "0 0 0").split()]),
            np.array([float(v) for v in o.get("rpy", "0 0 0").split()]))

def urdf_inertial(link, mass, com, I):
    inert = ET.SubElement(link, "inertial")
    ET.SubElement(inert, "origin", xyz=fmt(com), rpy="0 0 0")
    ET.SubElement(inert, "mass", value=f"{mass:.4f}")
    ET.SubElement(inert, "inertia", ixx=f"{I[0,0]:.6e}", ixy=f"{I[0,1]:.6e}", ixz=f"{I[0,2]:.6e}",
                  iyy=f"{I[1,1]:.6e}", iyz=f"{I[1,2]:.6e}", izz=f"{I[2,2]:.6e}")

# --------------------------------------------------------------------------------------
def write_urdf(c=CAMERA):
    root, links, joints = read_arm()
    robot = ET.Element("robot", name="xarm7_tool")
    # the arm visuals reference these by name only; declare them so the URDF is standalone
    ET.SubElement(robot, "material", name="White").append(ET.Element("color", rgba="1 1 1 1"))
    ET.SubElement(robot, "material", name="Silver").append(ET.Element("color", rgba="0.753 0.753 0.753 1"))
    for ln in ARM_LINKS:
        l = ET.fromstring(ET.tostring(links[ln]))
        for m in l.iter("mesh"):
            m.set("filename", "../meshes/xarm7/visual/" + os.path.basename(m.get("filename")))
        robot.append(l)
    for jn in ARM_JOINTS:
        j = ET.fromstring(ET.tostring(joints[jn]))
        lim = j.find("limit"); lim.set("effort", str(TAU_LIMIT[int(jn[-1]) - 1]))
        robot.append(j)
    ET.SubElement(robot, "link", name="link_eef")
    j = ET.SubElement(robot, "joint", name="joint_eef", type="fixed")
    ET.SubElement(j, "parent", link="link7"); ET.SubElement(j, "child", link="link_eef")
    ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")

    T = tool_geometry()
    tool = ET.SubElement(robot, "link", name="tool")
    urdf_inertial(tool, *combine([T["fixed"][:3], T["blade"]]))
    for name, pos, R, rgba in T["visuals"]:
        e = ET.SubElement(tool, "visual", name=f"{name}_visual")
        ET.SubElement(e, "origin", xyz=fmt(pos), rpy=fmt(R_to_rpy(R)))
        ET.SubElement(ET.SubElement(e, "geometry"), "mesh", filename=f"../meshes/tool/{TOOL_MESHES[name]}",
                      scale=fmt([TOOL["scale"]] * 3))
        ET.SubElement(ET.SubElement(e, "material", name=f"{name}_mat"), "color", rgba=fmt(rgba))
    for name, t, s, pos, R, part in T["cols"]:
        tags = ("visual", "collision") if part == "blade" else ("collision",)
        for tag in tags:
            e = ET.SubElement(tool, tag, name=f"{name}_{tag}")
            ET.SubElement(e, "origin", xyz=fmt(pos), rpy=fmt(R_to_rpy(R)))
            g = ET.SubElement(e, "geometry")
            if t == "box": ET.SubElement(g, "box", size=fmt(s))
            else: ET.SubElement(g, "cylinder", radius=f"{s[0]}", length=f"{s[1]}")
            if tag == "visual":
                rgba = "0.1 0.1 0.12 1" if name == "rubber" else "0.75 0.75 0.78 1"
                ET.SubElement(ET.SubElement(e, "material", name=f"{name}_mat"), "color", rgba=rgba)
    j = ET.SubElement(robot, "joint", name="tool_joint", type="fixed")
    ET.SubElement(j, "parent", link="link_eef"); ET.SubElement(j, "child", link="tool")
    ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
    p, R = T["tcp"]
    ET.SubElement(robot, "link", name="tool_tcp")
    j = ET.SubElement(robot, "joint", name="tool_tcp_joint", type="fixed")
    ET.SubElement(j, "parent", link="tool"); ET.SubElement(j, "child", link="tool_tcp")
    ET.SubElement(j, "origin", xyz=fmt(p), rpy=fmt(R_to_rpy(R)))
    if c["link"]:
        cam = ET.SubElement(robot, "link", name="camera_link")
        urdf_inertial(cam, c["mass"], np.zeros(3), box_inertia(c["mass"], c["size"]))
        for tag in ("visual", "collision"):
            e = ET.SubElement(cam, tag, name=f"camera_{tag}")
            ET.SubElement(e, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(e, "geometry"), "box", size=fmt(c["size"]))
        j = ET.SubElement(robot, "joint", name="camera_joint", type="fixed")
        ET.SubElement(j, "parent", link=c["link"]); ET.SubElement(j, "child", link="camera_link")
        cp, cR = camera_pose(c)
        ET.SubElement(j, "origin", xyz=fmt(cp), rpy=fmt(R_to_rpy(cR)))
        # optical frame: z along the optical axis, x right, y down
        ET.SubElement(robot, "link", name="camera_depth_optical_frame")
        j = ET.SubElement(robot, "joint", name="camera_depth_optical_joint", type="fixed")
        ET.SubElement(j, "parent", link="camera_link"); ET.SubElement(j, "child", link="camera_depth_optical_frame")
        ET.SubElement(j, "origin", xyz="0 0 0", rpy=fmt((-math.pi / 2, 0, -math.pi / 2)))
    ET.indent(robot)
    path = os.path.join(OUT, "urdf", "xarm7_tool.urdf")
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?>\n<!-- Generated by scripts/generate.py: xArm7 with the printed squeegee\n'
                '     tool (holder + clamp + rubber) on the flange. Tool masses are placeholders,\n'
                '     inertia from the meshes. Effort = ArmTorqueLimit. -->\n')
        f.write(ET.tostring(robot, encoding="unicode"))
    return path

# --------------------------------------------------------------------------------------
def mj_geom(parent, t, s, pos, R, rgba, name=None, **kw):
    a = dict(type=t, pos=fmt(pos), quat=fmt(R2quat(R)), rgba=fmt(rgba))
    a["size"] = fmt(np.array(s)/2) if t == "box" else f"{s[0]:.6g} {s[1]/2:.6g}"
    if name: a["name"] = name
    a.update(kw)
    return ET.SubElement(parent, "geom", **a)

def mj_inertial(body, mass, com, I):
    ET.SubElement(body, "inertial", pos=fmt(com), mass=f"{mass:.4f}",
                  fullinertia=fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))

def add_camera(body, c=CAMERA):
    cp, cR = camera_pose(c)
    cam = ET.SubElement(body, "body", name="camera_link", pos=fmt(cp), quat=fmt(R2quat(cR)))
    mj_inertial(cam, c["mass"], np.zeros(3), box_inertia(c["mass"], c["size"]))
    mj_geom(cam, "box", c["size"], np.zeros(3), np.eye(3), (0.15, 0.15, 0.18, 1), name="camera_body",
            **{"class": "arm_col"}, group="1")
    ET.SubElement(cam, "site", name="camera_link", size="0.005", rgba="0 0.6 1 1")
    # MuJoCo cameras look along their -z with y up: -z = camera x, y = camera z
    R = np.column_stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    ET.SubElement(cam, "camera", name="depth_camera", pos="0 0 0", quat=fmt(R2quat(R)), fovy=f"{c['depth_fov_deg'][1]:g}")

def build_robot(parent_body, t=TOOL, c=CAMERA):
    root, links, joints = read_arm()
    def add_link(body, ln):
        l = links[ln]
        inn = l.find("inertial")
        if inn is not None:
            p, rpy = origin(inn); i = inn.find("inertia")
            g = lambda k: float(i.get(k))
            ET.SubElement(body, "inertial", pos=fmt(p), mass=inn.find("mass").get("value"),
                          fullinertia=fmt([g("ixx"), g("iyy"), g("izz"), g("ixy"), g("ixz"), g("iyz")]))
        for v in l.findall("visual"):
            p, rpy = origin(v); mesh = os.path.splitext(os.path.basename(v.find("geometry/mesh").get("filename")))[0]
            ET.SubElement(body, "geom", type="mesh", mesh=mesh, pos=fmt(p), quat=fmt(R2quat(rpy2R(*rpy))),
                          **{"class": "visual"})
        for c in l.findall("collision"):
            p, rpy = origin(c); g = c.find("geometry")[0]
            if g.tag == "cylinder":
                s = (float(g.get("radius")), float(g.get("length")))
                mj_geom(body, "cylinder", s, p, rpy2R(*rpy), (0.5, 0.5, 0.5, 0.0), **{"class": "arm_col"})
            elif g.tag == "box":
                s = [float(x) for x in g.get("size").split()]
                mj_geom(body, "box", s, p, rpy2R(*rpy), (0.5, 0.5, 0.5, 0.0), **{"class": "arm_col"})
            elif g.tag == "sphere":
                ET.SubElement(body, "geom", type="sphere", size=g.get("radius"), pos=fmt(p), **{"class": "arm_col"})
    base = ET.SubElement(parent_body, "body", name="link_base")
    add_link(base, "link_base")
    if c["link"] == "link_base":
        add_camera(base, c)
    body = base
    for i, jn in enumerate(ARM_JOINTS):
        j = joints[jn]; p, rpy = origin(j)
        child = ET.SubElement(body, "body", name=j.find("child").get("link"), pos=fmt(p), quat=fmt(R2quat(rpy2R(*rpy))))
        lim = j.find("limit"); dyn = j.find("dynamics")
        ET.SubElement(child, "joint", name=jn, axis="0 0 1", range=f"{lim.get('lower')} {lim.get('upper')}",
                      damping=dyn.get("damping") if dyn is not None else "1", armature="0.05")
        add_link(child, j.find("child").get("link"))
        if c["link"] == j.find("child").get("link"):
            add_camera(child, c)
        body = child
    # ---- tool on the flange (link7) ----
    T = tool_geometry(t)
    tool = ET.SubElement(body, "body", name="tool")
    ET.SubElement(tool, "site", name="ft_sensor", pos="0 0 0", size="0.01", rgba="1 0 0 0.3")
    mj_inertial(tool, *T["fixed"])
    for name, pos, R, rgba in T["visuals"]:
        ET.SubElement(tool, "geom", type="mesh", mesh=name, pos=fmt(pos), quat=fmt(R2quat(R)), rgba=fmt(rgba), **{"class": "visual"})
    for name, typ, s, pos, R, part in T["cols"]:
        if part == "fixed":
            mj_geom(tool, typ, s, pos, R, (0.85, 0.55, 0.15, 0.0), name=f"tool_{name}", **{"class": "tool_col"})
    blade = ET.SubElement(tool, "body", name="blade")
    p, R = T["tcp"]
    if t["compliance"]:
        ET.SubElement(blade, "joint", name="blade_compliance", type="slide", axis=fmt(R[:, 2] + 0.0),
                      range=f"{-t['compliance_range']} {t['compliance_range']}",
                      stiffness=str(t["compliance_stiffness"]), damping=str(t["compliance_damping"]), springref="0")
    mj_inertial(blade, *T["blade"])
    for name, typ, s, pos, Rg, part in T["cols"]:
        if part == "blade" and name == "rubber":
            mj_geom(blade, typ, s, pos, Rg, (0.1, 0.1, 0.12, 1), name=f"tool_{name}", **{"class": "rubber"})
        elif part == "blade":   # metal channel: visible, collides like the rest of the tool
            mj_geom(blade, typ, s, pos, Rg, (0.75, 0.75, 0.78, 1), name=f"tool_{name}", **{"class": "tool_col"}, group="1")
    ET.SubElement(blade, "site", name="tool_tcp", pos=fmt(p), quat=fmt(R2quat(R)), size="0.006", rgba="0 1 0 1")

def mj_root(name):
    mj = ET.Element("mujoco", model=name)
    ET.SubElement(mj, "compiler", angle="radian", meshdir="../meshes", autolimits="true",
                  balanceinertia="true")  # link4 inertia violates A+B>=C slightly
    ET.SubElement(mj, "option", timestep="0.001", integrator="implicitfast", cone="elliptic")
    d = ET.SubElement(mj, "default")
    dv = ET.SubElement(d, "default", **{"class": "visual"}); ET.SubElement(dv, "geom", contype="0", conaffinity="0", group="2", rgba="0.9 0.9 0.92 1")
    # robot geoms collide with the world, not with each other (self-collision is left to the planner)
    da = ET.SubElement(d, "default", **{"class": "arm_col"}); ET.SubElement(da, "geom", contype="1", conaffinity="0", group="3")
    dt = ET.SubElement(d, "default", **{"class": "tool_col"}); ET.SubElement(dt, "geom", contype="1", conaffinity="0", group="3", friction="0.6 0.005 0.0001")
    # rubber: soft contact (time-const 40 ms, damping ratio 1) and low friction (wet glass)
    dr = ET.SubElement(d, "default", **{"class": "rubber"}); ET.SubElement(dr, "geom", contype="1", conaffinity="0", group="1",
                                                                             friction="0.35 0.005 0.0001", solref="0.04 1", solimp="0.9 0.95 0.002", condim="3")
    dw = ET.SubElement(d, "default", **{"class": "world"}); ET.SubElement(dw, "geom", contype="0", conaffinity="1", group="0")
    asset = ET.SubElement(mj, "asset")
    for f in sorted(os.listdir(os.path.join(OUT, "meshes/xarm7/visual"))):
        ET.SubElement(asset, "mesh", name=os.path.splitext(f)[0], file=f"xarm7/visual/{f}")
    for name, f in TOOL_MESHES.items():
        ET.SubElement(asset, "mesh", name=name, file=f"tool/{f}", scale=fmt([TOOL["scale"]] * 3))
    return mj, asset

def add_actuators_sensors(mj):
    act = ET.SubElement(mj, "actuator")
    for i, jn in enumerate(ARM_JOINTS):
        ET.SubElement(act, "motor", name=f"tau{i+1}", joint=jn, ctrlrange=f"{-TAU_LIMIT[i]} {TAU_LIMIT[i]}")
    sen = ET.SubElement(mj, "sensor")
    ET.SubElement(sen, "force", name="ft_force", site="ft_sensor")
    ET.SubElement(sen, "torque", name="ft_torque", site="ft_sensor")
    ET.SubElement(sen, "framepos", name="tcp_pos", objtype="site", objname="tool_tcp")

def write_mjcf_robot():
    mj, _ = mj_root("xarm7_tool")
    wb = ET.SubElement(mj, "worldbody")
    build_robot(wb)
    add_actuators_sensors(mj)
    ET.indent(mj)
    path = os.path.join(OUT, "mjcf", "xarm7_tool.xml")
    open(path, "w").write("<!-- Generated by scripts/generate.py -->\n" + ET.tostring(mj, encoding="unicode"))
    return path

def surface_rotation(s):
    """Rotation of the surface against its straight pose (facing the robot along -x), in the link_base = world axes."""
    return rpy2R(0.0, -math.radians(s["tilt_deg"]), math.radians(s["yaw_deg"]))

def build_scene(s=SCENE, t=TOOL, c=CAMERA):
    """MJCF of the scene. The body "window" holds the surface with everything around it, whatever its kind; the site
    glass_center is the centre of the surface."""
    board = s["kind"] == "board"
    mj, asset = mj_root(f"xarm7_{s['kind']}_scene")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", rgb1="0.25 0.27 0.3", rgb2="0.3 0.32 0.35", width="512", height="512")
    ET.SubElement(asset, "material", name="grid", texture="grid", texrepeat="8 8")
    ET.SubElement(mj, "visual").append(ET.Element("headlight", diffuse="0.6 0.6 0.6", ambient="0.3 0.3 0.3"))
    wb = ET.SubElement(mj, "worldbody")
    ET.SubElement(wb, "light", pos="0 -1 3", dir="0.2 0.4 -1", directional="true")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="3 3 0.1", material="grid", **{"class": "world"})
    bx, by, bz = s["base_pos"]
    ET.SubElement(wb, "geom", name="stand", type="box", size=f"{s['stand_xy']/2} {s['stand_xy']/2} {bz/2:.4f}", pos=f"{bx} {by} {bz/2:.4f}", rgba="0.35 0.35 0.4 1", **{"class": "world"})
    # window: glass surface at x = glass_x (facing the robot), frame around it, sill below; or a board with its tray
    gx, gw, gh, gb, fw, fd = s["glass_x"], s["glass_w"], s["glass_h"], s["glass_bottom"], s["frame_w"], s["frame_depth"]
    th = s["glass_thickness"]; zc = gb + gh/2
    win = ET.SubElement(wb, "body", name="window", pos=f"{bx + gx:.4f} {by + s['offset_y']} 0")
    if s["yaw_deg"] or s["tilt_deg"]:                       # about the centre of the surface, not the body origin
        R = surface_rotation(s)
        centre = np.array([bx + gx, by + s["offset_y"], zc])
        win.set("pos", fmt(centre - R @ [0, 0, zc]))
        win.set("quat", fmt(R2quat(R)))
    glass, frame, sill = ("0.97 0.97 0.97 1", "0.68 0.7 0.73 1", "0.68 0.7 0.73 1") if board else (
        "0.6 0.8 0.95 0.35", "0.95 0.95 0.95 1", "0.85 0.85 0.85 1")
    ET.SubElement(win, "geom", name="glass", type="box", size=f"{th/2} {gw/2} {gh/2}", pos=f"{th/2} 0 {zc}",
                  rgba=glass, friction="0.35 0.005 0.0001", **{"class": "world"})
    # frame protrudes `frame_lip` towards the robot (realistic lip the blade must not hit)
    lip = s["frame_lip"]
    prefix = "board_" if board else ""      # the names tell a window from a board (cv/synth.py labels geoms by name)
    for nm, size, pos in [
        ("frame_top", (fd/2, gw/2 + fw, fw/2), (-lip + fd/2, 0, gb + gh + fw/2)),
        ("frame_bottom", (fd/2, gw/2 + fw, fw/2), (-lip + fd/2, 0, gb - fw/2)),
        ("frame_left", (fd/2, fw/2, gh/2), (-lip + fd/2, gw/2 + fw/2, zc)),
        ("frame_right", (fd/2, fw/2, gh/2), (-lip + fd/2, -gw/2 - fw/2, zc))]:
        ET.SubElement(win, "geom", name=prefix + nm, type="box", size=fmt(size), pos=fmt(pos), rgba=frame, **{"class": "world"})
    sd, st = s["sill_depth"], s["sill_thickness"]
    ET.SubElement(win, "geom", name="board_frame_tray" if board else "sill", type="box", size=f"{sd/2} {gw/2 + fw + s['sill_overhang']} {st/2}",
                  pos=f"{-lip - sd/2 + fd:.4f} 0 {gb - fw - st/2:.4f}", rgba=sill, **{"class": "world"})
    if board:
        wm, wt = s["wall_margin"], s["wall_thickness"]
        ET.SubElement(win, "geom", name="wall", type="box", size=fmt((wt/2, gw/2 + fw + wm, gh/2 + fw + wm)),
                      pos=fmt((-lip + fd + wt/2, 0, zc)), rgba="0.8 0.76 0.68 1", **{"class": "world"})
    ET.SubElement(win, "site", name="glass_center", pos=f"0 0 {zc}", size="0.01", rgba="1 1 0 1")
    mount = ET.SubElement(wb, "body", name="arm_mount", pos=f"{bx} {by} {bz}")
    build_robot(mount, t, c)
    add_actuators_sensors(mj)
    return mj

def write_mjcf_scene(s=SCENE, t=TOOL, c=CAMERA, path=None):
    """mjcf/scene_<kind>.xml, or another `path`; there the meshes are found relative to it (works in the container too)."""
    mj = build_scene(s, t, c)
    if path:
        mj.find("compiler").set("meshdir", os.path.relpath(os.path.join(OUT, "meshes"), os.path.realpath(os.path.dirname(path))))
    ET.indent(mj)
    path = path or os.path.join(OUT, "mjcf", f"scene_{s['kind']}.xml")
    open(path, "w").write("<!-- Generated by scripts/generate.py -->\n" + ET.tostring(mj, encoding="unicode"))
    return path

# --------------------------------------------------------------------------------------
# ROS: one tool mesh in the flange frame (metres) + TCP for xarm_ros2 `add_other_geometry`
# --------------------------------------------------------------------------------------
def box_triangles(size, pos, R):
    """(12, 3, 3) triangles of a box with full extents `size`, centre `pos`, orientation `R`."""
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.asarray(size) / 2
    v = c @ R.T + pos
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([[v[a], v[b], v[c_]] for a, b, c_, d in quads for a, b, c_ in ((a, b, c_), (a, c_, d))])

def write_stl(path, tri):
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    rec["n"] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    rec["v"] = tri
    with open(path, "wb") as f:
        f.write(b"window_washer tool assembly, flange frame, metres".ljust(80, b" "))
        f.write(np.uint32(len(tri)).tobytes())
        f.write(rec.tobytes())

def write_ros_tool(t=TOOL, c=CAMERA):
    T = tool_geometry(t)
    k = t["scale"]
    tris = [pos + load_stl(os.path.join(MESH_TOOL, TOOL_MESHES[name])) * k @ R.T for name, pos, R, _ in T["visuals"]]
    tris += [box_triangles(s, pos, R) for _, typ, s, pos, R, part in T["cols"] if part == "blade"]
    parts = [T["fixed"], T["blade"]]
    on_flange = c["link"] == "link7"              # then the camera is part of the payload and of the tool mesh
    if on_flange:
        cp, cR = camera_pose(c)
        tris.append(box_triangles(c["size"], cp, cR))
        parts.append((c["mass"], cp, cR @ box_inertia(c["mass"], c["size"]) @ cR.T))
    os.makedirs(os.path.join(ROS_DESC, "meshes"), exist_ok=True)
    os.makedirs(os.path.join(ROS_DESC, "config"), exist_ok=True)
    mesh = os.path.normpath(os.path.join(ROS_DESC, "meshes", "tool_assembly.stl"))
    write_stl(mesh, np.concatenate(tris))
    M, com, _ = combine(parts)
    p, R = T["tcp"]
    cfg = os.path.normpath(os.path.join(ROS_DESC, "config", "tool.yaml"))
    with open(cfg, "w") as f:
        f.write("# Generated by sim/xarm7_window_head/scripts/generate.py - do not edit by hand.\n"
                "# Tool on the xArm7 flange: mesh origin = flange frame, TCP = centre of the rubber edge\n"
                "# (x along the blade, z into the glass). Values feed xarm_ros2 `add_other_geometry`.\n"
                f"mesh: tool_assembly.stl\nmass: {M:.4f}\ncom_xyz: [{', '.join(f'{x:.5f}' for x in com)}]\n"
                f"tcp_xyz: [{', '.join(f'{x:.5f}' for x in p)}]\ntcp_rpy: [{', '.join(f'{x:.5f}' for x in R_to_rpy(R))}]\n")
        if c["link"]:
            cp, cR = camera_pose(c)
            f.write("# depth camera: camera_link in the frame of camera_parent"
                    + (" (on the flange: included in mesh and mass above)" if on_flange else "") + "\n"
                    f"camera_parent: {'link_eef' if on_flange else c['link']}\n"
                    f"camera_xyz: [{', '.join(f'{x:.5f}' for x in cp)}]\n"
                    f"camera_rpy: [{', '.join(f'{x:.5f}' for x in R_to_rpy(cR))}]\n")
    return mesh, cfg

def window_ground_truth(s=SCENE):
    """The scene's window in the link_base frame, as perception will report it (window_washer_msgs/Window).

    Returns (centre of the glass surface, rotation, width, height). Rotation columns: x along the width,
    y up along the height, z the glass normal pointing out of the glass towards the robot.
    """
    p = np.array([s["glass_x"], s["offset_y"], s["glass_bottom"] + s["glass_h"] / 2 - s["base_pos"][2]])
    R = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
    return p, surface_rotation(s) @ R, s["glass_w"], s["glass_h"]

BY_GENERATE = "Generated by sim/xarm7_window_head/scripts/generate.py - do not edit by hand."

def write_window_sim(s=SCENE, path=None, header=BY_GENERATE):
    """config/window_sim.yaml or board_sim.yaml: the scene's window (ground truth) for the simulated window source."""
    p, R, w, h = window_ground_truth(s)
    q = R2quat(R)                                  # w, x, y, z
    cfg = path or os.path.normpath(os.path.join(ROS_DESC, "config", f"{s['kind']}_sim.yaml"))
    with open(cfg, "w") as f:
        f.write(f"# {header}\n"
                f"# Ground truth of the simulated scene's {s['kind']} (window_washer_msgs/Window): centre of the glass surface;\n"
                "# x along the width, y up, z the glass normal towards the robot. On the real arm perception reports it.\n"
                f"frame_id: link_base\nposition: [{', '.join(f'{x:.5f}' for x in p)}]\n"
                f"quat_xyzw: [{', '.join(f'{x:.6f}' for x in (*q[1:], q[0]))}]\nwidth: {w:.4f}\nheight: {h:.4f}\n")
        if s["kind"] != "window":                  # Window.from_yaml: window if missing
            f.write(f"kind: {s['kind']}\n")
    return cfg

def write_scene_sim(s=SCENE, path=None, header=BY_GENERATE):
    """config/scene_sim.yaml or board_scene.yaml: frame, sill or tray, and stand, for the MoveIt collision objects."""
    board = s["kind"] == "board"
    cfg = path or os.path.normpath(os.path.join(ROS_DESC, "config", "board_scene.yaml" if board else "scene_sim.yaml"))
    under = "tray" if board else "sill"
    with open(cfg, "w") as f:
        f.write(f"# {header}\n"
                f"# Surroundings of the simulated scene's {s['kind']} and the arm's stand [m] (window_washer scene_objects).\n"
                "# frame: bars around the glass; lip = how far they stick out of the glass plane towards the robot.\n"
                f"# {under}: under the bottom bar, back face flush with the frame's back; overhang past the frame per side.\n"
                "# stand: box under link_base, its top face at the link_base origin.\n"
                f"frame: {{width: {s['frame_w']:.4f}, depth: {s['frame_depth']:.4f}, lip: {s['frame_lip']:.4f}}}\n"
                f"glass: {{thickness: {s['glass_thickness']:.4f}}}\n"
                f"{under}: {{depth: {s['sill_depth']:.4f}, thickness: {s['sill_thickness']:.4f}, "
                f"overhang: {s['sill_overhang']:.4f}}}\n"
                f"stand: {{size: [{s['stand_xy']:.4f}, {s['stand_xy']:.4f}, {s['base_pos'][2]:.4f}]}}\n")
    return cfg

if __name__ == "__main__":
    u = write_urdf()
    r = write_mjcf_robot()
    ros = write_ros_tool()
    scenes = [write(s) for s in (SCENE, BOARD) for write in (write_mjcf_scene, write_window_sim, write_scene_sim)]
    print("wrote", u, r, *ros, *scenes, sep="\n  ")
    T = tool_geometry()
    M, com, I = combine([T["fixed"], T["blade"]])
    p, R = T["tcp"]
    print(f"tool mass {M:.3f} kg, CoM {fmt(com, 4)} m (flange frame)")
    print(f"tcp {fmt(p, 4)} m, blade direction (tcp z) {fmt(R[:, 2], 3)}, "
          f"tilt from flange axis {math.degrees(math.acos(R[2, 2])):.1f} deg")

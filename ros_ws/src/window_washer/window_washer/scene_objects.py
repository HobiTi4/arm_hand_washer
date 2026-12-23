"""Collision boxes around the window (frame bars, sill, glass) and the arm's stand, without ROS.

The scene_objects node turns them into MoveIt collision objects; tests compare them with the MuJoCo scene.
Dimensions are those of config/scene_sim.yaml (generated from SCENE in generate.py).
"""
from dataclasses import dataclass

import numpy as np
import yaml

# How deep the tool may go behind the glass surface [m]: the 5 mm press plus a margin. The tool is allowed to touch
# window_glass, window_glass_limit stops it from going any deeper.
PRESS_LIMIT = 0.010


@dataclass(frozen=True)
class Box:
    """name; size: full extents along the box axes [m]; position, rotation (3x3): box centre and axes in frame_id."""
    name: str
    size: np.ndarray
    position: np.ndarray
    rotation: np.ndarray
    frame_id: str

    def corners(self):
        """(8, 3) corners in frame_id; index bits 0/1/2 = +x/+y/+z side of the box."""
        signs = np.array([[1 if i & b else -1 for b in (1, 2, 4)] for i in range(8)])
        return self.position + (signs * self.size / 2) @ self.rotation.T


def window_boxes(window, frame_width, frame_depth, frame_lip, sill_depth, sill_thickness, sill_overhang,
                 glass_thickness):
    """Frame bars, sill and glass of `window` (a window.Window), in window.frame_id.

    Box axes are the window's (x along the width, y up, z the normal towards the robot). The frame bars surround the
    glass, `frame_width` wide and `frame_depth` deep, sticking out `frame_lip` from the glass plane towards the robot.
    The sill lies under the bottom bar, its back face flush with the frame's back, `sill_overhang` past the frame on
    each side. The glass is `glass_thickness` behind its surface (no glass boxes if 0); window_glass_limit is the same box
    PRESS_LIMIT further back. Bars at +-u are named after the sign of u (window x), since left and right depend on the
    side one looks from.
    """
    w, h, fw = window.width / 2, window.height / 2, frame_width
    zf = frame_lip - frame_depth / 2                       # centre of the frame bars along the normal
    local = [  # name, centre (u, v, z), size (u, v, z)
        ("window_frame_top", (0, h + fw / 2, zf), (2 * (w + fw), fw, frame_depth)),
        ("window_frame_bottom", (0, -h - fw / 2, zf), (2 * (w + fw), fw, frame_depth)),
        ("window_frame_pos_x", (w + fw / 2, 0, zf), (fw, 2 * h, frame_depth)),
        ("window_frame_neg_x", (-w - fw / 2, 0, zf), (fw, 2 * h, frame_depth)),
        ("window_sill", (0, -h - fw - sill_thickness / 2, frame_lip - frame_depth + sill_depth / 2),
         (2 * (w + fw + sill_overhang), sill_thickness, sill_depth)),
    ]
    if glass_thickness > 0:
        for name, z in ("window_glass", 0.0), ("window_glass_limit", -PRESS_LIMIT):          # z of the front face
            local.append((name, (0, 0, z - glass_thickness / 2), (2 * w, 2 * h, glass_thickness)))
    R = window.rotation
    return [Box(name, np.array(size, float), window.to_frame(c[0], c[1]) + c[2] * window.normal, R.copy(),
                window.frame_id) for name, c, size in local]


def stand_box(size, frame_id="link_base"):
    """The stand the arm sits on: a box of `size` (x, y, z) centred under the frame_id origin, its top face there."""
    size = np.asarray(size, float)
    return Box("stand", size, np.array([0.0, 0.0, -size[2] / 2]), np.eye(3), frame_id)


def load_params(path):
    """Keyword arguments of window_boxes plus `stand_size`, from a file written like config/scene_sim.yaml."""
    with open(path) as f:
        d = yaml.safe_load(f)
    return dict(frame_width=d["frame"]["width"], frame_depth=d["frame"]["depth"], frame_lip=d["frame"]["lip"],
                sill_depth=d["sill"]["depth"], sill_thickness=d["sill"]["thickness"],
                sill_overhang=d["sill"]["overhang"], glass_thickness=d["glass"]["thickness"],
                stand_size=[float(x) for x in d["stand"]["size"]])

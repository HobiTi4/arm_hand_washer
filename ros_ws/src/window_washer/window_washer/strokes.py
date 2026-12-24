"""Wiping strokes over a window: vertical lanes, each wiped top -> bottom with the blade horizontal.

Pure Python + numpy (no ROS). The contact force comes from position control: the TCP goes `press_depth` behind the
glass surface and the blade compliance turns that into force (4000 N/m: 5 mm ~ 20 N).

TCP frame (config/tool.yaml; tool_tcp in the MJCF and link_tcp in xarm_ros2 are this same frame): x along the blade,
z into the glass. In contact TCP z = -window normal, TCP x = -window x, so TCP y = +window y (up). With this choice
the flange sits below the blade and leads it on the way down (as simlib.WORK_Q); that comes from the bend in the tool
and says nothing about the rubber.
`drag_deg` turns the tool about TCP x (right hand): a positive angle tips TCP z towards -window y, the wiping direction.
The rubber edge then goes first and the blade body follows: the rubber is pushed, like a scraper. A negative angle drags
the edge behind the blade body, like a hand-held squeegee.
"""
from dataclasses import dataclass
import math

import numpy as np

BLADE_LENGTH = 0.250      # [m] TOOL["blade_length"] in sim/xarm7_window_head/scripts/generate.py
# Default drag: only for clearance, not for wiping quality. Without it the tool stem hits the window sill in the last
# ~4 cm of every lane (scene check in tests/system/test_strokes_sim.py).
DRAG_DEG = 10.0
# Default distance off the glass before and after a stroke: at the bottom of the inner lanes the wrist is next to
# the robot stand, and 2 cm is as far as the arm can back off there (5 mm press + 15 mm of air).
APPROACH_DIST = 0.02


@dataclass(frozen=True)
class Waypoint:
    """TCP pose in the window's frame_id: position [m] (3,), rotation 3x3 (columns = TCP x, y, z axes)."""
    label: str
    position: np.ndarray
    rotation: np.ndarray

    @property
    def in_contact(self):
        """True for the waypoints where the blade presses on the glass."""
        return self.label.startswith("press")


def lane_offsets(width, blade_length=BLADE_LENGTH, overlap=0.03, edge_margin=0.02):
    """Lane centres u [m] along the window width (from the centre, ascending): the fewest evenly spaced lanes whose
    blade sweeps cover the glass from margin to margin with neighbours overlapping by at least `overlap`."""
    usable = width - 2 * edge_margin
    if blade_length <= 0 or overlap < 0 or edge_margin < 0:
        raise ValueError("blade_length must be > 0, overlap and edge_margin >= 0")
    if usable < blade_length - 1e-9:
        raise ValueError(f"glass {width:.3f} m is narrower than the blade {blade_length:.3f} m + 2 x margin {edge_margin:.3f} m")
    if overlap >= blade_length:
        raise ValueError(f"overlap {overlap:.3f} m must be smaller than the blade {blade_length:.3f} m")
    span = max(usable - blade_length, 0.0)                     # travel of the lane centre
    n = 1 + math.ceil(span / (blade_length - overlap) - 1e-9)
    return np.linspace(-span / 2, span / 2, n)


def tcp_rotation(window, drag_deg=0.0):
    """TCP orientation while wiping `window` (see the module docstring)."""
    Rw = window.rotation
    R0 = np.column_stack([-Rw[:, 0], Rw[:, 1], -Rw[:, 2]])
    a = math.radians(drag_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return R0 @ Rx


def wipe_strokes(window, blade_length=BLADE_LENGTH, press_depth=0.005, approach_dist=APPROACH_DIST, overlap=0.03,
                 edge_margin=0.02, drag_deg=DRAG_DEG):
    """Strokes over `window` (window_washer.window.Window), one per lane, ordered along +window x.

    Each stroke is a list of 4 Waypoints: approach (`approach_dist` off the glass, in front of the lane top),
    press_start (lane top, `press_depth` behind the surface), press_end (lane bottom, same depth), retract
    (`approach_dist` off the glass at the lane bottom). The TCP and the blade ends stay `edge_margin` inside the glass.
    A negative press_depth keeps the blade that far off the glass (dry run); if that is farther than `approach_dist`,
    approach and retract are at the ends of the lane itself: the wrist has no room to back off more (see APPROACH_DIST).
    Poses are in window.frame_id.
    """
    if not np.isfinite([blade_length, press_depth, approach_dist, overlap, edge_margin, drag_deg]).all():
        raise ValueError("stroke parameters must be finite")
    if approach_dist <= 0:
        raise ValueError("approach_dist must be > 0")
    approach_dist = max(approach_dist, -press_depth)
    v_top, v_bottom = window.height / 2 - edge_margin, -window.height / 2 + edge_margin
    if v_top <= v_bottom:
        raise ValueError(f"glass {window.height:.3f} m is not taller than 2 x margin {edge_margin:.3f} m")
    R = tcp_rotation(window, drag_deg)
    n = window.normal
    strokes = []
    for u in lane_offsets(window.width, blade_length, overlap, edge_margin):
        top, bottom = window.to_frame(u, v_top), window.to_frame(u, v_bottom)
        strokes.append([Waypoint("approach", top + approach_dist * n, R),
                        Waypoint("press_start", top - press_depth * n, R),
                        Waypoint("press_end", bottom - press_depth * n, R),
                        Waypoint("retract", bottom + approach_dist * n, R)])
    return strokes

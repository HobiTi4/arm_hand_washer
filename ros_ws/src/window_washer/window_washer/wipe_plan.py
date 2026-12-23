"""The plan of a wiping run, without ROS: what the planner returns, the safety checks inspect and the executor runs."""
from dataclasses import dataclass

import numpy as np

from window_washer.window import Window


@dataclass(frozen=True)
class LanePath:
    """One lane as one continuous joint motion: approach -> press_start -> press_end -> retract.

    u: lane centre along the window width [m from the centre]; v_top, v_bottom: the part of the height that is wiped.
    t: (n,) seconds from the start of the lane, increasing from 0; q: (n, 7) joint1..joint7 [rad].
    wiping: (n,) bool, True from press_start to press_end, also in a dry run (the blade touches only if press_depth >= 0).
    """
    u: float
    v_top: float
    v_bottom: float
    t: np.ndarray
    q: np.ndarray
    wiping: np.ndarray


@dataclass(frozen=True)
class WipePlan:
    """Lanes in the order they are wiped. The motions between lanes are planned by the executor (off the surface).

    press_depth: TCP depth behind the surface along the lanes [m]; negative = the blade stays that far off it (dry run).
    Approach and retract poses are never closer to the surface than the lane itself: max(approach_dist, -press_depth) off it.
    coverage: share of the surface area (0..1) the lanes wipe; < 1 if a part is out of reach, `notes` then says what.
    """
    window: Window
    press_depth: float
    lanes: tuple
    coverage: float
    notes: tuple = ()

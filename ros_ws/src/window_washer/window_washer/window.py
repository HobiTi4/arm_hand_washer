"""The window to wipe, without ROS: the same fields as window_washer_msgs/Window, as numpy arrays.

Pure Python + numpy, so planners and tests use it without a ROS install.
"""
from dataclasses import dataclass

import numpy as np
import yaml


@dataclass(frozen=True)
class Window:
    """Glass of one window pane.

    position: centre of the glass surface [m], in `frame_id`.
    rotation: 3x3, columns x along the width (to the right seen from the robot), y up along the height, z the glass
        normal towards the robot.
    width, height: visible glass [m] along x and y.
    kind: "window" (glass) or "board" (whiteboard; the "glass" is then the board's face).

    Impossible data (NaN, a left-handed or scaled rotation, a size <= 0) raises ValueError: it would otherwise turn
    into plausible-looking poses for a wrong plane.
    """
    position: np.ndarray
    rotation: np.ndarray
    width: float
    height: float
    frame_id: str = "link_base"
    kind: str = "window"

    def __post_init__(self):
        R = np.asarray(self.rotation, float)
        if np.shape(self.position) != (3,) or not np.isfinite(self.position).all():
            raise ValueError(f"window position must be 3 finite numbers, got {self.position}")
        if R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:   # NaN fails too
            raise ValueError(f"window rotation must be a right-handed 3x3 rotation matrix, got {R.tolist()}")
        if not (np.isfinite([self.width, self.height]).all() and self.width > 0 and self.height > 0):
            raise ValueError(f"window size must be finite and > 0, got {self.width} x {self.height} m")

    @property
    def normal(self):
        """Unit glass normal, pointing out of the glass towards the robot."""
        return self.rotation[:, 2]

    def to_frame(self, u, v):
        """Points on the glass at window coordinates u (along the width) and v (along the height), metres from the
        centre, in `frame_id`. u, v broadcast like numpy arrays; the result has shape (..., 3)."""
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        return self.position + u[..., None] * self.rotation[:, 0] + v[..., None] * self.rotation[:, 1]

    def corners(self):
        """(4, 3) corners of the glass: (+x, -y), (-x, -y), (-x, +y), (+x, +y) in window axes. Seen from the robot,
        window x points to the right, so this is bottom right, bottom left, top left, top right."""
        w, h = self.width / 2, self.height / 2
        return self.to_frame([w, -w, -w, w], [-h, -h, h, h])

    @classmethod
    def from_yaml(cls, path):
        """Load a window written like config/window_sim.yaml (position, quat_xyzw, width, height, frame_id)."""
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(np.array(d["position"], float), matrix_from_quat_xyzw(d["quat_xyzw"]),
                   float(d["width"]), float(d["height"]), d.get("frame_id", "link_base"),
                   d.get("kind", "window"))


def matrix_from_quat_xyzw(q):
    """Rotation matrix of a quaternion in ROS order (x, y, z, w); normalised first."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_xyzw_from_matrix(R):
    """Quaternion in ROS order (x, y, z, w) of a rotation matrix, with w >= 0."""
    R = np.asarray(R, float)
    w = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    if w > 1e-6:
        q = np.array([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w])
    else:                                          # 180 deg turn: take the largest diagonal element
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = np.zeros(4)
        q[i], q[j], q[k], q[3] = s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s, (R[k, j] - R[j, k]) / s
    return q / np.linalg.norm(q)

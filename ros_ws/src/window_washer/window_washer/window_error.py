"""A deterministic error applied to a Window, to test how precise perception must be. Pure numpy, no ROS."""
import numpy as np

from window_washer.window import Window


def axis_angle_matrix(axis, angle):
    """Rotation matrix of `angle` [rad] about the unit vector `axis` (Rodrigues)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def apply_error(window, normal_offset=0.0, offset_x=0.0, offset_y=0.0, tilt_deg=0.0, tilt_axis_deg=0.0):
    """A copy of `window` with a known pose error; width, height and frame stay the same.

    normal_offset: shift of the centre along the glass normal [m] (positive: towards the robot).
    offset_x, offset_y: shift of the centre along the window x (width) and y (height) axes [m].
    tilt_deg: rotation of the window about its centre [deg], about an in-plane axis that makes the angle
        tilt_axis_deg with window x (0: about x, 90: about y), measured towards window y.
    All offsets and the tilt axis are taken in the original (true) window axes.
    """
    R = window.rotation
    position = window.position + normal_offset * R[:, 2] + offset_x * R[:, 0] + offset_y * R[:, 1]
    phi = np.radians(tilt_axis_deg)
    axis = np.cos(phi) * R[:, 0] + np.sin(phi) * R[:, 1]
    rotation = axis_angle_matrix(axis, np.radians(tilt_deg)) @ R
    return Window(position, rotation, window.width, window.height, window.frame_id)

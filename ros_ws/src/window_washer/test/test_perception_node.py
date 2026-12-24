"""perception with an ONNX model: a tiny network that tells the classes by their colours in cv/classes.py stands in for the trained one."""
import struct

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Header
from window_washer.image_msg import from_msg, to_msg

import window_washer.cv_path  # noqa: F401  (classes)
import classes  # isort: skip


def field(number, value):
    """One protobuf field: int -> varint, str / bytes -> length-delimited."""
    def varint(n):
        out = b""
        while n > 127:
            out, n = out + bytes([n & 127 | 128]), n >> 7
        return out + bytes([n])
    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    value = value.encode() if isinstance(value, str) else value
    return varint(number << 3 | 2) + varint(len(value)) + value


def colour_model():
    """ONNX file (bytes): one 1x1 convolution whose largest output is the class with the closest colour."""
    c = (np.array([classes.COLOURS[k] for k in range(5)]) / 255 - classes.MEAN) / classes.STD
    tensors = {"w": 2 * c.reshape(5, 3, 1, 1), "b": -(c ** 2).sum(1)}

    def value(name, channels):
        dims = b"".join(field(1, field(1, n)) for n in (1, channels, classes.HEIGHT, classes.WIDTH))
        return field(1, name) + field(2, field(1, field(1, 1) + field(2, dims)))

    node = b"".join(field(1, n) for n in ("x", "w", "b")) + field(2, "y") + field(4, "Conv")
    init = b"".join(field(5, b"".join(field(1, n) for n in t.shape) + field(2, 1) + field(8, name)
                          + field(9, struct.pack(f"<{t.size}f", *t.ravel()))) for name, t in tensors.items())
    graph = field(1, node) + field(2, "g") + init + field(11, value("x", 3)) + field(12, value("y", 5))
    return field(1, 8) + field(7, graph) + field(8, field(2, 13))


@pytest.fixture
def node(tmp_path):
    from window_washer.perception import Perception
    (tmp_path / "colours.onnx").write_bytes(colour_model())
    rclpy.init(args=["--ros-args", "-p", f"model:={tmp_path / 'colours.onnx'}"])
    node = Perception()
    t = TransformStamped(header=Header(frame_id="link_eef"), child_frame_id="camera_color_optical_frame")
    t.transform.translation.x, t.transform.rotation.w = 0.1, 1.0
    node.tf.set_transform_static(t, "test")
    yield node
    node.destroy_node()
    rclpy.try_shutdown()


def camera_images(encoding="rgb8", d=(0.0,) * 5):
    """A 1280 x 720 picture of all classes, its depth and camera info, and the labels at 640 x 360."""
    label = np.zeros((360, 640), np.uint8)
    for k in range(1, 5):
        label[40 * k:40 * k + 100, 100 * k:100 * k + 90] = k
    rgb = np.kron(classes.colourize(label), np.ones((2, 2, 1), np.uint8))
    if encoding == "bgr8":
        rgb = rgb[..., ::-1]
    depth = np.kron(500 + label.astype(np.uint16), np.ones((2, 2), np.uint16))
    header = Header(frame_id="camera_color_optical_frame")
    info = CameraInfo(header=header, width=1280, height=720, d=list(d), k=[920.0, 0.0, 639.5, 0.0, 921.0, 359.5, 0.0, 0.0, 1.0])
    return to_msg(rgb, encoding, header), to_msg(depth, "16UC1", header), info, label


@pytest.mark.parametrize("encoding", ["rgb8", "bgr8"])
def test_view_of_a_large_picture(node, encoding):
    color, depth, info, label = camera_images(encoding)
    view = node.view(color, depth, info, q=np.zeros(7))
    assert (view.label == label).all()
    assert np.allclose(view.depth, 0.5 + label / 1000)
    assert np.allclose(view.K, (460, 460.5, 319.5, 179.5))      # half the size, the middle stays the middle
    # zero pose of the xArm7: the flange hangs 0.206 m in front of and 0.1205 m above the base, z down, x forward
    assert np.allclose(view.p, [0.306, 0, 0.1205], atol=1e-3)
    assert np.allclose(view.R, np.diag([1, -1, -1]), atol=1e-3)


def test_images_that_do_not_fit_are_refused(node):
    color, depth, info, _ = camera_images()
    small = to_msg(from_msg(depth)[::2, ::2], "16UC1", depth.header)
    with pytest.raises(ValueError, match="align_depth"):
        node.view(color, small, info, q=np.zeros(7))
    narrow = [to_msg(from_msg(m)[:, :960], m.encoding, m.header) for m in (color, depth)]
    info.width = 960
    with pytest.raises(ValueError, match="16:9"):
        node.view(*narrow, info, q=np.zeros(7))


def test_still_needs_joint_states_before_and_after():
    from window_washer.perception import ArmHistory
    q = np.arange(7.0)
    history = ArmHistory()
    for t in np.arange(10.0, 12.0, 0.02):
        history.add(t, q + (0.01 * (t - 11.0) if t > 11.0 else 0))
    assert np.allclose(history.still(10.2, 11.0)[0], q)
    assert history.still(10.5, 11.5) == (None, "the arm moves")
    assert "no /joint_states" in history.still(9.0, 10.5)[1] and "no /joint_states" in history.still(11.5, 12.5)[1]
    for t in np.arange(12.5, 13.5, 0.02):                       # 0.5 s of joint states missing
        history.add(t, q + 0.01)
    assert "no /joint_states" in history.still(11.9, 13.0)[1]

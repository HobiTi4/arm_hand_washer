"""sensor_msgs/Image <-> numpy arrays, for the encodings the camera uses (no cv_bridge needed)."""
import numpy as np
from sensor_msgs.msg import Image

DTYPES = {"rgb8": (np.uint8, 3), "bgr8": (np.uint8, 3), "mono8": (np.uint8, 1), "16UC1": (np.uint16, 1)}    # type, channels


def to_msg(array, encoding, header):
    """(h, w) or (h, w, 3) array of the encoding's type -> Image."""
    h, w = array.shape[:2]
    return Image(header=header, height=h, width=w, encoding=encoding, is_bigendian=0, step=array.nbytes // h, data=array.tobytes())


def from_msg(msg):
    """Image -> (h, w) or (h, w, 3) array; colours always as RGB. ValueError for an unknown encoding."""
    if msg.encoding not in DTYPES or msg.is_bigendian:
        raise ValueError(f"image encoding {msg.encoding} (big endian: {msg.is_bigendian}) is not supported")
    dtype, channels = DTYPES[msg.encoding]
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * channels * dtype().nbytes]    # rows may be padded
    a = np.ascontiguousarray(a).view(dtype).reshape((msg.height, msg.width, channels)[:2 if channels == 1 else 3])
    return a[..., ::-1] if msg.encoding == "bgr8" else a

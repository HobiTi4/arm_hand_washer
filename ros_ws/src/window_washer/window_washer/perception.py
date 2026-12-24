"""perception: finds the window or board in the pictures of the depth camera and publishes it on WINDOW_RAW_TOPIC.

Uses colour, aligned depth, camera info and /joint_states (topics.py). A picture counts only if the arm stood still from STILL_TIME
before to STILL_TIME after it arrived; the joint angles of that time and the model of the arm give the pose of the flange, the
static transforms the mount of the camera on it. Header stamps are not used: the clock of a computer may jump by seconds.
The views of several arm poses (view_poses in config/poc.yaml) are combined (surface_detector.py); a Window is published for every
new picture once all four edges were seen, until then PERCEPTION_STATUS_TOPIC and the log say what is missing.
PERCEPTION_RESET_SERVICE forgets the views: call it when the arm base or the window has moved.
"""
import os
import time
from collections import deque

import mujoco
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.contact_force import JOINTS, ArmModel
from window_washer.image_msg import from_msg
from window_washer.image_msg import to_msg as image_to_msg
from window_washer.live_view import draw
from window_washer.surface_detector import SurfaceDetector, View, load_segmentation
from window_washer.topics import (CAMERA_INFO_TOPIC, COLOR_TOPIC, DEPTH_TOPIC, JOINT_STATES_TOPIC, LABEL_TOPIC, PERCEPTION_IMAGE_TOPIC,
                                  PERCEPTION_RESET_SERVICE, PERCEPTION_STATUS_TOPIC, WINDOW_RAW_TOPIC)
from window_washer.window import matrix_from_quat_xyzw
from window_washer.window_msg import WINDOW_QOS, to_msg

FLANGE_FRAME = "link_eef"       # = link7 of the model; the camera hangs on it by static transforms (config/tool.yaml, camera driver)
STILL_TIME = 0.5                # [s] before and after a picture in which the arm must not move ...
STILL = 0.001                   # ... by more than this [rad], any joint
MAX_GAP = 0.2                   # [s] between two joint states of that time
PICTURE_PERIOD = 0.15           # [s] at least between two pictures that are looked at
SAME_PICTURE = 0.3              # [s] within which colour, depth and camera info of one picture arrive
SILENCE = 5.0                   # [s] without pictures before the log says so
NO_PICTURE = "no picture from a standing arm yet"
MOVES = "the arm moves"
LIVE_PERIOD = 0.5               # [s] between two pictures on PERCEPTION_IMAGE_TOPIC
LIVE_WAIT = 5.0                 # [s] without a new evaluation before pictures without one are shown; at once if the arm moves


class ArmHistory:
    """Joint angles of the last seconds with the time they arrived: was the arm still, and where?"""

    def __init__(self):
        self.samples = deque()                      # (time.monotonic(), (7,) angles)

    def add(self, t, q):
        self.samples.append((t, q))
        while t - self.samples[0][0] > 5.0:
            self.samples.popleft()

    def still(self, begin, end):
        """(joint angles, "") if the arm stood still from `begin` to `end`, else (None, why not). Needs samples of that whole time."""
        samples = [s for s in list(self.samples) if begin <= s[0] <= end]
        if np.diff([begin, *(s[0] for s in samples), end]).max() > MAX_GAP:
            return None, f"no {JOINT_STATES_TOPIC} around the picture"
        q = np.array([s[1] for s in samples])
        if np.ptp(q, axis=0).max() > STILL:
            return None, MOVES
        return np.median(q, axis=0), ""


class Perception(Node):
    def __init__(self):
        super().__init__("perception")
        segmentation = self.declare_parameter("segmentation", "onnx").value
        default_model = os.path.join(get_package_share_directory("window_washer"), "models", "surface_seg.onnx")
        model = self.declare_parameter("model", default_model).value
        if segmentation not in ("onnx", "oracle"):
            raise ValueError(f"segmentation must be 'onnx' or 'oracle', not {segmentation!r}")
        self.segment = load_segmentation(model) if segmentation == "onnx" else None
        frame_lip = self.declare_parameter("frame_lip", 0.015).value
        self.detector = SurfaceDetector(frame_lip)
        self.arm = ArmModel(os.path.join(get_package_share_directory("window_washer_description"), "mjcf", "xarm7_tool.xml"))
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(WindowMsg, WINDOW_RAW_TOPIC, 10)
        self.status = self.create_publisher(String, PERCEPTION_STATUS_TOPIC, WINDOW_QOS)
        self.status.publish(String(data=NO_PICTURE))

        # Messages are only stored, in their own thread, so that the time they arrive is right; the work is done by a timer.
        store = MutuallyExclusiveCallbackGroup()
        newest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)     # fits any publisher
        self.topics = {"color": (Image, COLOR_TOPIC), "depth": (Image, DEPTH_TOPIC), "info": (CameraInfo, CAMERA_INFO_TOPIC)}
        if self.segment is None:
            self.topics["label"] = Image, LABEL_TOPIC
        for name, (kind, topic) in self.topics.items():
            self.create_subscription(kind, topic, lambda msg, name=name: self.on_image(name, msg), newest, callback_group=store)
        self.create_subscription(JointState, JOINT_STATES_TOPIC, self.on_joint_states, 50, callback_group=store)
        self.parts = {}                             # of the picture that is arriving: name -> (time, message)
        # complete pictures that wait for STILL_TIME to pass; not more, so that results are never seconds late on a slow computer
        self.pictures = deque(maxlen=5)
        self.history = ArmHistory()
        self.last_picture = self.last_report = time.monotonic()
        self.create_service(Trigger, PERCEPTION_RESET_SERVICE, self.on_reset)
        self.create_timer(0.05, self.work, clock=Clock(clock_type=ClockType.STEADY_TIME))
        # The live view for people has its own thread and never holds up the work above.
        self.live = self.create_publisher(Image, PERCEPTION_IMAGE_TOPIC, 1)
        self.newest_color = None                    # message
        self.evaluated = None                       # (time, colour message, its View or None, Window or None, text)
        self.shown = None                           # colour message shown last
        self.not_evaluated = "waiting for the other images of the camera"       # why newest_color is not
        self.create_timer(LIVE_PERIOD, self.show, clock=Clock(clock_type=ClockType.STEADY_TIME),
                          callback_group=MutuallyExclusiveCallbackGroup())
        self.get_logger().info(f"segmentation {segmentation}{': ' + model if self.segment else ''}; the glass is taken {1000 * frame_lip:.1f} mm "
                               "behind the front of the window frame (frame_lip): measure it on site")

    def on_joint_states(self, msg):
        if set(JOINTS) <= set(msg.name):
            position = dict(zip(msg.name, msg.position, strict=True))
            self.history.add(time.monotonic(), np.array([position[j] for j in JOINTS]))

    def on_image(self, name, msg):
        now = time.monotonic()
        if name == "color":
            self.newest_color = msg
        self.parts[name] = now, msg
        self.parts = {n: p for n, p in self.parts.items() if now - p[0] < SAME_PICTURE}
        if len(self.parts) == len(self.topics):
            if now - self.last_picture >= PICTURE_PERIOD:
                self.pictures.append((min(t for t, _ in self.parts.values()), now, {n: m for n, (_, m) in self.parts.items()}))
                self.last_picture = now
            self.parts = {}

    def on_reset(self, _request, response):
        self.pictures.clear()
        self.detector.reset()
        self.status.publish(String(data=NO_PICTURE))
        response.success, response.message = True, "all views forgotten"
        self.get_logger().info(response.message)
        return response

    def work(self):
        """Look at the oldest picture for which the time after it has passed."""
        now, log = time.monotonic(), self.get_logger()
        if now - max(self.last_picture, self.last_report) > SILENCE:
            self.last_report = now
            text = f"no pictures: {', '.join(topic for _, topic in self.topics.values())} must all arrive"
            self.status.publish(String(data=text))
            log.warn(text)
        if not self.pictures or now - self.pictures[0][1] < STILL_TIME + 0.05:
            return
        first, last, picture = self.pictures.popleft()
        q, why = self.history.still(first - STILL_TIME, last + STILL_TIME)
        if q is None:
            self.not_evaluated = why
            if why == MOVES:
                self.evaluated = None
            log.info(f"picture ignored: {why}", throttle_duration_sec=SILENCE)
            return
        try:
            view = self.view(**picture, q=q)
        except (TransformException, ValueError) as e:
            text = f"picture ignored, {'the mount of the camera is unknown' if isinstance(e, TransformException) else 'it does not fit'}: {e}"
            self.status.publish(String(data=text))
            self.evaluated = time.monotonic(), picture["color"], None, None, text
            log.warn(text, throttle_duration_sec=SILENCE)
            return
        self.detector.add(view)
        window, text = self.detector.detect()
        self.evaluated = time.monotonic(), picture["color"], view, window, text
        self.status.publish(String(data=text))
        if window is None:
            log.info(f"no window yet, {len(self.detector.views)} views: {text}", throttle_duration_sec=2.0)
            return
        self.pub.publish(to_msg(window, picture["color"].header.stamp))
        log.info(text, throttle_duration_sec=2.0)

    def show(self):
        """Publish the live view: the picture evaluated last, or the newest one if none was evaluated for a while."""
        if not self.live.get_subscription_count():
            return
        evaluated, color, view, window = self.evaluated, self.newest_color, None, None
        text = f"NOT EVALUATED: {self.not_evaluated}"
        if evaluated and (evaluated[1] is not self.shown) and time.monotonic() - evaluated[0] < LIVE_WAIT:
            _, color, view, window, text = evaluated
        elif evaluated and time.monotonic() - evaluated[0] < LIVE_WAIT:
            return                                  # the next evaluated picture comes soon
        if color is None or color is self.shown:
            return
        self.shown = color
        try:
            self.live.publish(image_to_msg(draw(from_msg(color), text, view, window), "rgb8", color.header))
        except ValueError as e:
            self.get_logger().warn(f"no live view: {e}", throttle_duration_sec=60.0)

    def camera_pose(self, q, frame):
        """(R, p) of the camera's optical frame in link_base at the joint angles q."""
        m, d = self.arm.m, self.arm.d
        d.qpos[:] = 0
        d.qpos[self.arm.qadr] = q
        mujoco.mj_kinematics(m, d)
        base, flange = d.body("link_base"), d.body("link7")
        B, F = base.xmat.reshape(3, 3), flange.xmat.reshape(3, 3)
        t = self.tf.lookup_transform(FLANGE_FRAME, frame, Time()).transform         # static: the time does not matter
        R = matrix_from_quat_xyzw([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
        p = np.array([t.translation.x, t.translation.y, t.translation.z])
        return B.T @ F @ R, B.T @ (flange.xpos + F @ p - base.xpos)

    def view(self, color, depth, info, q, label=None):
        """View of the segmentation's size from images of any 16:9 size, taken at the joint angles q. ValueError if they do not fit."""
        rgb, depth = from_msg(color), from_msg(depth)
        h, w = depth.shape
        if rgb.shape[:2] != (h, w) or (info.height, info.width) != (h, w):
            raise ValueError(f"colour {rgb.shape[1]} x {rgb.shape[0]}, depth {w} x {h} and camera info {info.width} x {info.height} must have "
                             "the same size: start the camera with align_depth.enable:=true")
        if abs(w / h - 16 / 9) > 0.01:
            raise ValueError(f"the segmentation needs 16:9 images, got {w} x {h}: set rgb_camera.color_profile, e.g. 1280x720x15")
        if np.abs(info.d).max(initial=0) > 1e-3:
            self.get_logger().warn(f"the lens distortion {list(info.d)} of the colour camera is ignored: the edges may be some mm off",
                                   throttle_duration_sec=60.0)
        R, p = self.camera_pose(q, color.header.frame_id)
        label = self.segment(rgb, R) if label is None else from_msg(label)
        rows, cols = label.shape
        s = cols / w
        fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
        depth = depth[((np.arange(rows) + 0.5) / s).astype(int)][:, ((np.arange(cols) + 0.5) / s).astype(int)]
        return View(label, depth / 1000, (fx * s, fy * s, (cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5), R, p)


def main():
    rclpy.init()
    node = Perception()
    executor = MultiThreadedExecutor(num_threads=4)         # store, work, transforms, live view
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

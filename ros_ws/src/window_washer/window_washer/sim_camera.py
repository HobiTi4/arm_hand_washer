"""sim_camera: the D435i on the flange in simulation, with the topics of the real one (realsense2_camera with align_depth).

Follows /joint_states in a MuJoCo scene (parameter `scene_xml`) and publishes what the camera sees at ~5 Hz: colour, depth aligned
to it (16UC1, mm, with the noise of a D435i; clear glass has no depth), camera info and, for perception with
segmentation:=oracle, the exact class of every pixel (LABEL_TOPIC). Images carry the stamp of the joint state they show. It also
publishes the static transform camera_link -> optical frame, as the RealSense driver does.
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")       # before mujoco is imported: without a display it finds no other way to render
import mujoco
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster

import window_washer.cv_path  # noqa: F401  (synth)
import synth  # isort: skip
from window_washer.contact_force import JOINTS
from window_washer.image_msg import to_msg
from window_washer.topics import CAMERA_INFO_TOPIC, COLOR_TOPIC, DEPTH_TOPIC, JOINT_STATES_TOPIC, LABEL_TOPIC

PERIOD = 0.2                                    # [s]
OPTICAL_FRAME = "camera_color_optical_frame"    # x right, y down, z forward


class SimCamera(Node):
    def __init__(self):
        super().__init__("sim_camera")
        share = get_package_share_directory("window_washer_description")
        scene = self.declare_parameter("scene_xml", os.path.join(share, "mjcf", "scene_window.xml")).value
        self.model = mujoco.MjModel.from_xml_path(scene)
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.jnt_qposadr[self.model.joint(j).id] for j in JOINTS]
        self.rng = np.random.default_rng()
        self.joints = None                      # the newest JointState with all arm joints that has not been rendered yet
        self.color, self.depth, self.label = (self.create_publisher(Image, t, 2) for t in (COLOR_TOPIC, DEPTH_TOPIC, LABEL_TOPIC))
        self.info = self.create_publisher(CameraInfo, CAMERA_INFO_TOPIC, 2)
        self.tf = StaticTransformBroadcaster(self)
        mount = TransformStamped(header=Header(stamp=self.get_clock().now().to_msg(), frame_id="camera_link"), child_frame_id=OPTICAL_FRAME)
        q = mount.transform.rotation            # camera_link: x forward, y left, z up
        q.x, q.y, q.z, q.w = -0.5, 0.5, -0.5, 0.5
        self.tf.sendTransform(mount)
        self.create_subscription(JointState, JOINT_STATES_TOPIC, self.on_joint_states, 1)
        self.create_timer(PERIOD, self.publish, clock=Clock(clock_type=ClockType.STEADY_TIME))      # the system clock may jump
        self.get_logger().info(f"simulated camera in {scene}")

    def on_joint_states(self, msg):
        if set(JOINTS) <= set(msg.name):
            self.joints = msg

    def publish(self):
        if self.joints is None:
            self.get_logger().info(f"waiting for {JOINT_STATES_TOPIC}", throttle_duration_sec=5.0)
            return
        joints, self.joints = self.joints, None
        position = dict(zip(joints.name, joints.position, strict=True))
        self.data.qpos[self.qadr] = [position[j] for j in JOINTS]
        mujoco.mj_forward(self.model, self.data)
        rgb, depth, label = synth.render_rgbd(self.model, self.data, "depth_camera")
        depth = np.rint(1000 * synth.add_depth_noise(depth, self.rng)).astype(np.uint16)
        header = Header(stamp=joints.header.stamp, frame_id=OPTICAL_FRAME)
        h, w = label.shape
        fx, fy, cx, cy = synth.colour_intrinsics(w, h)
        self.info.publish(CameraInfo(header=header, height=h, width=w, distortion_model="plumb_bob", d=[0.0] * 5,
                                     k=[fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0], r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                                     p=[fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]))
        self.color.publish(to_msg(rgb, "rgb8", header))
        self.depth.publish(to_msg(depth, "16UC1", header))
        self.label.publish(to_msg(label, "mono8", header))


def main():
    rclpy.init()
    node = SimCamera()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

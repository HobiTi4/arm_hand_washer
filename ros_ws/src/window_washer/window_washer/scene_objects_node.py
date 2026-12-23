"""scene_objects: the window's frame, sill and glass and the arm's stand as collision objects in MoveIt's planning scene.

The stand is added once at start; the window objects are replaced on every /window message. The squeegee tool is
allowed to touch the glass (the blade presses a few mm into it), and link_base to sit on the stand.
The sizes of the frame, sill, glass and stand come from the `scene_file` parameter (default:
window_washer_description/config/scene_sim.yaml).
"""
import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, Pose, Quaternion
from moveit_msgs.msg import AllowedCollisionEntry, CollisionObject, PlanningScene, PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.scene_objects import load_params, stand_box, window_boxes
from window_washer.window import quat_xyzw_from_matrix
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg


def collision_object(box):
    """scene_objects.Box -> moveit_msgs/CollisionObject (ADD: replaces an object with the same id)."""
    x, y, z, w = quat_xyzw_from_matrix(box.rotation)
    obj = CollisionObject(id=box.name, operation=CollisionObject.ADD)
    obj.header.frame_id = box.frame_id
    obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(s) for s in box.size])]
    obj.primitive_poses = [Pose(position=Point(x=float(box.position[0]), y=float(box.position[1]),
                                               z=float(box.position[2])),
                                orientation=Quaternion(x=float(x), y=float(y), z=float(z), w=float(w)))]
    return obj


def allow_collision(acm, a, b):
    """Allow contact between links/objects a and b in a moveit_msgs/AllowedCollisionMatrix (in place)."""
    for name in (a, b):
        if name not in acm.entry_names:
            acm.entry_names.append(name)
            for e in acm.entry_values:
                e.enabled.append(False)
            acm.entry_values.append(AllowedCollisionEntry(enabled=[False] * len(acm.entry_names)))
    i, j = acm.entry_names.index(a), acm.entry_names.index(b)
    acm.entry_values[i].enabled[j] = acm.entry_values[j].enabled[i] = True


class SceneObjects(Node):
    def __init__(self):
        super().__init__("scene_objects")
        default_file = os.path.join(get_package_share_directory("window_washer_description"), "config", "scene_sim.yaml")
        self.window_params = load_params(self.declare_parameter("scene_file", default_file).value)
        self.stand_size = self.window_params.pop("stand_size")       # the rest are window_boxes arguments
        self.tool_link = self.declare_parameter("tool_link", "other_geometry_link").value   # xarm_ros2 add_other_geometry
        self.base_link = self.declare_parameter("base_link", "link_base").value
        self.get_scene = self.create_client(GetPlanningScene, "/get_planning_scene")
        self.apply_scene = self.create_client(ApplyPlanningScene, "/apply_planning_scene")

    def call(self, client, request):
        """Blocking service call; only before spinning (from main)."""
        while not client.wait_for_service(timeout_sec=2.0):
            self.get_logger().info(f"waiting for {client.srv_name} (move_group)")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def start(self):
        """Add the stand and the allowed collisions (link_base on the stand, tool on the glass; the ACM is sent
        whole, so it is read first), then follow /window."""
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        acm = self.call(self.get_scene, req).scene.allowed_collision_matrix
        allow_collision(acm, self.base_link, "stand")
        allow_collision(acm, self.tool_link, "window_glass")
        stand = stand_box(self.stand_size, self.base_link)
        scene = PlanningScene(is_diff=True, allowed_collision_matrix=acm)
        scene.robot_state.is_diff = True
        scene.world.collision_objects = [collision_object(stand)]
        ok = self.call(self.apply_scene, ApplyPlanningScene.Request(scene=scene)).success
        self.get_logger().info(f"stand {stand.size.round(3).tolist()} under {self.base_link}: {'ok' if ok else 'FAILED'}")
        self.create_subscription(WindowMsg, WINDOW_TOPIC, self.on_window, WINDOW_QOS)

    def on_window(self, msg):
        boxes = window_boxes(from_msg(msg), **self.window_params)
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        scene.world.collision_objects = [collision_object(b) for b in boxes]   # same ids: replace the previous
        names = [b.name for b in boxes]
        future = self.apply_scene.call_async(ApplyPlanningScene.Request(scene=scene))
        future.add_done_callback(lambda f: self.get_logger().info(
            f"window objects {names}: {'ok' if f.result() and f.result().success else 'FAILED'}"))


def main():
    rclpy.init()
    node = SceneObjects()
    try:
        node.start()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

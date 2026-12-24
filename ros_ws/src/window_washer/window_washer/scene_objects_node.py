"""scene_objects: the window's or board's frame, sill or tray, wall and glass, the arm's stand and the floor as collision
objects in MoveIt's planning scene.

The window objects are replaced on every valid /window message (in the base_link frame), and those that the new kind does
not have are removed. Once a second the node checks that move_group still has the stand and has confirmed the current
window; if not (first start, a lost message, move_group restarted, another scene_file), it sends everything again. The
squeegee tool is allowed to touch the glass or the face of the board (the blade presses a few mm into it) but not to go
deeper than PRESS_LIMIT, and link_base to sit on the stand.
The sizes come from window_washer_description/config/scene_sim.yaml for a window and board_scene.yaml for a board. The
`scene_file` parameter replaces the file of its kind (a file with a `tray` is a board's) and gives the stand.
"""
import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, Pose, Quaternion
from moveit_msgs.msg import AllowedCollisionEntry, CollisionObject, PlanningScene, PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive
from window_washer_msgs.msg import Window as WindowMsg

from window_washer.scene_objects import floor_box, load_params, stand_box, window_boxes
from window_washer.window import quat_xyzw_from_matrix
from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, from_msg

CHECK_PERIOD = 1.0      # [s] between the checks that move_group still has the objects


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


def removal(name):
    return CollisionObject(id=name, operation=CollisionObject.REMOVE)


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
        config = os.path.join(get_package_share_directory("window_washer_description"), "config")
        scene_file = self.declare_parameter("scene_file", os.path.join(config, "scene_sim.yaml")).value
        self.params = {}                            # kind of the /window message -> window_boxes arguments
        for path in (os.path.join(config, "scene_sim.yaml"), os.path.join(config, "board_scene.yaml"), scene_file):
            params = load_params(path)
            self.stand_size = params.pop("stand_size")               # the last file counts: scene_file
            self.params["board" if params["board"] else "window"] = params
        self.tool_link = self.declare_parameter("tool_link", "other_geometry_link").value   # xarm_ros2 add_other_geometry
        self.base_link = self.declare_parameter("base_link", "link_base").value
        self.get_scene = self.create_client(GetPlanningScene, "/get_planning_scene")
        self.apply_scene = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.window_objects = []                    # of the last valid /window message
        self.confirmed = None                       # the window_objects that move_group confirmed last
        self.create_subscription(WindowMsg, WINDOW_TOPIC, self.on_window, WINDOW_QOS)
        self.create_timer(CHECK_PERIOD, self.check_scene)

    def check_scene(self):
        """Read the scene of move_group; on_scene fills it if it is a new one (first start, or move_group restarted)."""
        if not self.get_scene.service_is_ready():
            self.get_logger().info("waiting for move_group", throttle_duration_sec=5.0)
            return
        req = GetPlanningScene.Request()
        req.components.components = (PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
                                     | PlanningSceneComponents.ALLOWED_COLLISION_MATRIX)
        self.get_scene.call_async(req).add_done_callback(self.on_scene)

    def on_scene(self, future):
        """Send the stand, the floor, the allowed collisions (the ACM is sent whole, so it was read first) and the last
        window, unless move_group has all of it: a stand of our size, a confirmed window (a message sent before the service
        was discovered is lost without an error) and nothing that another process left of another kind of window."""
        scene = future.result().scene
        present = {o.id: o for o in scene.world.collision_objects}
        wanted = {o.id for o in self.window_objects}
        old = [removal(i) for i in sorted(present) if i.startswith("window_") and i not in wanted] if wanted else []
        stand = present.get("stand")
        size = stand_box(self.stand_size).size
        same_stand = stand and stand.primitives and np.array_equal(stand.primitives[0].dimensions, size)
        if same_stand and self.confirmed is self.window_objects and not old:
            return
        acm = scene.allowed_collision_matrix
        allow_collision(acm, self.base_link, "stand")
        allow_collision(acm, self.tool_link, "window_glass")       # not window_glass_limit: that one stops the tool
        below = [collision_object(box(self.stand_size, self.base_link)) for box in (stand_box, floor_box)]
        self.apply(PlanningScene(allowed_collision_matrix=acm), [*below, *self.window_objects, *old])

    def on_window(self, msg):
        if msg.header.frame_id != self.base_link:
            # MoveIt would place a window in a moving frame by the arm's pose now, not when the window was measured
            self.get_logger().error(f"window ignored: frame_id '{msg.header.frame_id}', must be '{self.base_link}'")
            return
        try:
            window = from_msg(msg)
        except ValueError as e:
            self.get_logger().error(f"window ignored: {e}")
            return
        if window.kind not in self.params:
            self.get_logger().error(f"window ignored: unknown kind '{window.kind}', must be one of {sorted(self.params)}")
            return
        previous = [o.id for o in self.window_objects]
        self.window_objects = [collision_object(b) for b in window_boxes(window, **self.params[window.kind])]
        ids = {o.id for o in self.window_objects}
        # one message, so there is never half a window: same ids replace the previous objects, the rest of them go
        self.apply(PlanningScene(), self.window_objects + [removal(i) for i in previous if i not in ids])

    def apply(self, scene, objects):
        """Send `scene` with `objects`, the current window among them, to move_group as a diff."""
        scene.is_diff = scene.robot_state.is_diff = True
        scene.world.collision_objects = objects
        window_objects = self.window_objects
        added, removed = ([o.id for o in objects if o.operation == op] for op in (CollisionObject.ADD, CollisionObject.REMOVE))

        def on_answer(future):
            ok = bool(future.result() and future.result().success)
            if ok:
                self.confirmed = window_objects
            self.get_logger().info(f"objects {added}{f', removed {removed}' if removed else ''}: {'ok' if ok else 'FAILED'}")

        self.apply_scene.call_async(ApplyPlanningScene.Request(scene=scene)).add_done_callback(on_answer)


def main():
    rclpy.init()
    node = SceneObjects()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

"""The scene_objects node without MoveIt: message helpers, scene_file parameter, which windows it accepts, what it sends
(needs moveit_msgs: runs under colcon test)."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from moveit_msgs.msg import AllowedCollisionEntry, AllowedCollisionMatrix, CollisionObject
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rclpy.task import Future

from window_washer.scene_objects import Box, stand_box, window_boxes
from window_washer.scene_objects_node import SceneObjects, allow_collision, collision_object
from window_washer.window import Window
from window_washer.window_msg import to_msg


def test_collision_object_is_the_box():
    R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])           # 90 deg about z
    obj = collision_object(Box("sill", np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0]), R, "link_base"))
    assert obj.id == "sill" and obj.operation == CollisionObject.ADD and obj.header.frame_id == "link_base"
    assert list(obj.primitives[0].dimensions) == [0.1, 0.2, 0.3]
    p, o = obj.primitive_poses[0].position, obj.primitive_poses[0].orientation
    assert (p.x, p.y, p.z) == (1.0, 2.0, 3.0)
    assert np.allclose([o.x, o.y, o.z, o.w], [0, 0, np.sqrt(0.5), np.sqrt(0.5)])


def test_allow_collision_adds_names_and_keeps_entries():
    acm = AllowedCollisionMatrix(entry_names=["link1", "link2"],
                                 entry_values=[AllowedCollisionEntry(enabled=[False, True]),
                                               AllowedCollisionEntry(enabled=[True, False])])
    allow_collision(acm, "link1", "stand")
    allow_collision(acm, "link1", "stand")                        # idempotent
    assert acm.entry_names == ["link1", "link2", "stand"]
    assert [list(e.enabled) for e in acm.entry_values] == [[False, True, True], [True, False, False],
                                                          [True, False, False]]


WINDOW_FILE = ("frame: {width: 0.07, depth: 0.08, lip: 0.02}\nglass: {thickness: 0.004}\n"
               "sill: {depth: 0.3, thickness: 0.04, overhang: 0.1}\nstand: {size: [0.4, 0.5, 0.9]}\n")
WINDOW_PARAMS = dict(frame_width=0.07, frame_depth=0.08, frame_lip=0.02, glass_thickness=0.004, sill_depth=0.3,
                     sill_thickness=0.04, sill_overhang=0.1, board=False, wall_lip=None)


@pytest.fixture
def make_node():
    """make_node(scene file or None) -> SceneObjects whose messages to move_group land in node.sent (lists of objects).
    They are confirmed at once with success = node.answer; None = no answer, unless a test sets it in node.answers later."""
    nodes = []

    def make(scene_file=None):
        rclpy.init(args=["--ros-args", "-p", f"scene_file:={scene_file}"] if scene_file else None)
        node = SceneObjects()
        node.sent, node.answers, node.answer = [], [], True

        def call_async(request):
            node.sent.append(request.scene.world.collision_objects)
            future = Future()
            node.answers.append(future)
            if node.answer is not None:
                future.set_result(ApplyPlanningScene.Response(success=node.answer))
            return future

        node.apply_scene = SimpleNamespace(call_async=call_async)
        nodes.append(node)
        return node

    yield make
    for node in nodes:
        node.destroy_node()
    rclpy.try_shutdown()


@pytest.mark.parametrize("kind", ["window", "board"])
def test_scene_file_replaces_the_sizes_of_its_kind_and_the_stand(make_node, tmp_path, kind):
    path = tmp_path / "scene.yaml"
    path.write_text(WINDOW_FILE if kind == "window" else WINDOW_FILE.replace("sill", "tray") + "wall: {lip: -0.03}\n")
    node = make_node(path)
    assert node.stand_size == [0.4, 0.5, 0.9]
    assert node.params[kind] == (WINDOW_PARAMS if kind == "window" else {**WINDOW_PARAMS, "board": True, "wall_lip": -0.03})
    other = node.params["board" if kind == "window" else "window"]           # the generated file
    assert other["board"] == (kind == "window") and other["frame_width"] == (0.02 if kind == "window" else 0.05)


def ids(objects, operation=CollisionObject.ADD):
    return {o.id for o in objects if o.operation == operation}


def test_objects_follow_the_kind_of_the_window(make_node):
    node = make_node()
    window = Window(np.array([0.75, 0.0, 0.45]), np.eye(3), 0.8, 1.0)
    node.on_window(to_msg(window))
    assert "window_sill" in ids(node.sent[0]) and not ids(node.sent[0], CollisionObject.REMOVE)
    node.on_window(to_msg(replace(window, kind="board")))                    # one message: new objects in, old ones out
    assert {"window_tray", "window_wall", "window_glass"} <= ids(node.sent[1])
    gone = ids(node.sent[1], CollisionObject.REMOVE)
    assert gone == ids(node.sent[0]) - ids(node.sent[1]) and {"window_sill", "window_wall_top"} <= gone
    assert ids(node.window_objects) == ids(node.sent[1]) and not ids(node.window_objects, CollisionObject.REMOVE)
    node.on_window(to_msg(replace(window, kind="door")))
    assert len(node.sent) == 2


def planning_scene(*names, stand_size=None):
    """The answer of /get_planning_scene as a finished future."""
    future = Future()
    response = GetPlanningScene.Response()
    response.scene.world.collision_objects = [CollisionObject(id=n) for n in names]
    if stand_size:
        response.scene.world.collision_objects.append(collision_object(stand_box(stand_size)))
    future.set_result(response)
    return future


def test_move_group_gets_everything_once_and_loses_the_leftovers(make_node):
    node = make_node()
    size = node.stand_size
    node.on_scene(planning_scene("window_sill", stand_size=size))            # no window yet: keep the one that is there
    assert ids(node.sent[0]) == {"stand", "floor"} and not ids(node.sent.pop(), CollisionObject.REMOVE)
    node.on_window(to_msg(Window(np.array([0.75, 0.0, 0.4]), np.eye(3), 1.2, 0.9, kind="board")))
    board = ids(node.sent.pop())
    node.on_scene(planning_scene())                                          # a new move_group
    assert ids(node.sent.pop()) == board | {"stand", "floor"}
    node.on_scene(planning_scene("floor", "somebody_elses", *board, stand_size=size))
    assert node.sent == []
    node.on_scene(planning_scene("floor", *board, stand_size=[0.3, 0.3, 0.7]))       # from another scene_file
    assert ids(node.sent.pop()) == board | {"stand", "floor"}
    # another scene_objects process had put a window there before this one started
    node.on_scene(planning_scene("floor", "somebody_elses", "window_sill", *board, stand_size=size))
    assert ids(node.sent[0], CollisionObject.REMOVE) == {"window_sill"} and ids(node.sent[0]) == board | {"stand", "floor"}


@pytest.mark.parametrize("answer", [None, False])
def test_window_is_sent_until_move_group_confirms_it(make_node, answer):
    """A restarted scene_objects finds its own stand and an old window in move_group; the first message, sent before the
    service is discovered, is lost (None) or refused (False)."""
    node = make_node()
    window = Window(np.array([0.75, 0.0, 0.45]), np.eye(3), 0.8, 1.0)
    scene = planning_scene("floor", *(b.id for b in node_objects(node, window)), stand_size=node.stand_size)
    node.answer = answer
    node.on_window(to_msg(window))
    node.on_scene(scene)
    node.answer = True
    node.on_scene(scene)
    assert len(node.sent) == 3 and all(node.window_objects == [o for o in s if o.id.startswith("window_")] for s in node.sent)
    node.on_scene(scene)                                                     # confirmed: silence
    assert len(node.sent) == 3


def test_a_late_answer_does_not_confirm_a_newer_window(make_node):
    node = make_node()
    window = Window(np.array([0.75, 0.0, 0.45]), np.eye(3), 0.8, 1.0)
    scene = planning_scene("floor", *(b.id for b in node_objects(node, window)), stand_size=node.stand_size)
    node.answer = None
    node.on_window(to_msg(window))
    node.on_window(to_msg(replace(window, width=0.9)))                       # lost
    node.answers[0].set_result(ApplyPlanningScene.Response(success=True))    # the first window has arrived, only now
    node.on_scene(scene)
    assert len(node.sent) == 3 and [o for o in node.sent[2] if o.id.startswith("window_")] == node.window_objects
    node.answers[2].set_result(ApplyPlanningScene.Response(success=True))
    node.on_scene(scene)
    assert len(node.sent) == 3


def node_objects(node, window):
    return [collision_object(b) for b in window_boxes(window, **node.params[window.kind])]


def test_bad_windows_are_ignored(make_node):
    """NaN sizes and windows in another frame must not replace the valid obstacles, nor stop the node."""
    node = make_node()
    node.on_window(to_msg(Window(np.array([0.75, 0.0, 0.45]), np.eye(3), 0.8, 1.0)))
    assert len(node.sent) == 1 and node.window_objects == node.sent[0]

    nan_height, zero_quaternion, camera_frame = (to_msg(Window(np.zeros(3), np.eye(3), 0.8, 1.0)) for _ in range(3))
    nan_height.height = float("nan")
    zero_quaternion.pose.orientation.w = 0.0
    camera_frame.header.frame_id = "camera_link"
    for bad in (nan_height, zero_quaternion, camera_frame):
        node.on_window(bad)
    assert len(node.sent) == 1 and node.window_objects == node.sent[0]

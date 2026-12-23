"""The scene_objects node's message helpers and scene_file parameter (needs moveit_msgs: runs under colcon test)."""
import numpy as np
import rclpy
from moveit_msgs.msg import AllowedCollisionEntry, AllowedCollisionMatrix, CollisionObject

from window_washer.scene_objects import Box
from window_washer.scene_objects_node import SceneObjects, allow_collision, collision_object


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


def test_sizes_come_from_the_scene_file(tmp_path):
    path = tmp_path / "scene.yaml"
    path.write_text("frame: {width: 0.07, depth: 0.08, lip: 0.02}\nglass: {thickness: 0.004}\n"
                    "sill: {depth: 0.3, thickness: 0.04, overhang: 0.1}\nstand: {size: [0.4, 0.5, 0.9]}\n")
    rclpy.init(args=["--ros-args", "-p", f"scene_file:={path}"])
    try:
        node = SceneObjects()
        assert node.stand_size == [0.4, 0.5, 0.9]
        assert node.window_params == dict(frame_width=0.07, frame_depth=0.08, frame_lip=0.02, glass_thickness=0.004,
                                          sill_depth=0.3, sill_thickness=0.04, sill_overhang=0.1)
        node.destroy_node()
    finally:
        rclpy.try_shutdown()

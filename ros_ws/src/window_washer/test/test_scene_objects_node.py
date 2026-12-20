"""Message helpers of the scene_objects node (needs moveit_msgs: runs under colcon test)."""
import numpy as np
from moveit_msgs.msg import AllowedCollisionEntry, AllowedCollisionMatrix, CollisionObject

from window_washer.scene_objects import Box
from window_washer.scene_objects_node import allow_collision, collision_object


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

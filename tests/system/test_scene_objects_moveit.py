"""MoveIt (fake hardware, headless) + scene_objects: the window's frame, sill, glass and the stand block the arm, also
after move_group restarts.

Brings up fake_moveit.launch.py with show_rviz:=false (RViz cannot open in the container), starts the
scene_objects node, publishes the scene's window and asks move_group whether arm states collide. Joint states come
from MuJoCo IK in the same scene, so they are known to hit (or not) a given scene geom.
"""
import subprocess
import time

import numpy as np
import pytest
import simlib
from helpers import start, stop
from window_washer.contact_force import JOINTS
from window_washer.scene_objects import load_params, window_boxes
from window_washer.strokes import wipe_strokes
from window_washer.window import Window

OBJECTS = {"stand", "window_frame_top", "window_frame_bottom", "window_frame_pos_x", "window_frame_neg_x",
           "window_sill", "window_glass", "window_glass_limit"}
# TCP orientations (columns: blade direction, ..., TCP z pressing into the surface)
R_VERTICAL = np.column_stack([[0.0, 0, 1], [0, -1, 0], [1, 0, 0]])   # blade vertical, pressing into the glass (+x)
R_DOWN = np.column_stack([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])       # blade along y, pressing down
R_SIDE = np.column_stack([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])       # blade along x, pressing along +y
# IK seeds giving states free of self-collision in MoveIt (the MJCF itself has no self-collisions)
SEED_GLASS = [1.023, 0.287, 0.198, 0.564, 1.801, -1.693, -0.26]
SEED_SILL = [0, -0.4, 0, 0.46, np.pi, -0.26, 1.57]
SEED_STAND = [-0.95, 1.222, -0.868, 1.682, 0.599, 1.826, -2.03]


def arm_states():
    """name -> (joint positions, object(s) every contact must involve, or None = valid). Targets in the world of
    scene_window.xml."""
    m, d = simlib.load_scene()
    gx = m.body("window").pos[0]                                    # glass surface, world x
    targets = {  # TCP target, orientation, IK seed, object hit
        "blade_3mm_into_glass": ((gx + 0.003, 0.0, 1.30), R_VERTICAL, SEED_GLASS, None),
        "blade_20mm_into_glass": ((gx + 0.020, 0.0, 1.30), R_VERTICAL, SEED_GLASS, ("window_glass_limit",)),
        "tool_150mm_into_glass": ((gx + 0.150, 0.0, 1.30), R_VERTICAL, SEED_GLASS, ("window_glass_limit",)),
        "blade_on_side_bar": ((gx, -0.425, 1.30), R_VERTICAL, SEED_GLASS, ("window_frame_pos_x",)),
        "blade_into_sill": ((gx - 0.10, 0.0, 0.89), R_DOWN, SEED_SILL, ("window_sill",)),
        # no "arm link through the glass" case: at glass_x 0.75 m the links cannot reach the glass plane
        "tool_into_stand": ((0.0, -0.13, 0.85), R_SIDE, SEED_STAND, ("stand",)),
    }
    states = {}
    for name, (p, R, q0, hit) in targets.items():
        q, err = simlib.ik(m, d, "tool_tcp", np.array(p), R, q0=q0)
        assert err < 2e-3, (name, err)
        states[name] = (q, hit)
    # a real press pose: 5 mm deep with the default drag angle, half way down an inner lane
    _, start, end, _ = wipe_strokes(Window.from_yaml(simlib.WINDOW_SIM))[1]
    base = d.body("link_base")
    Rb = base.xmat.reshape(3, 3).copy()
    q, err = simlib.ik(m, d, "tool_tcp", base.xpos + Rb @ (start.position + end.position) / 2, Rb @ start.rotation)
    assert err < 1e-5, err
    states["stroke_press"] = (q, None)
    # simlib's MoveIt-like collision model must agree with MoveIt: the working pose is free, the old one (wrist
    # folded over the base) collides with the base / stand
    states["work_pose"] = (simlib.WORK_Q.copy(), None)
    states["wrist_folded_on_base"] = (simlib.FOLDED_Q.copy(), ("link_base", "stand"))
    # the free state is free only thanks to the allowed collision: the rubber is in the glass
    assert ("glass", "tool_rubber") in simlib.contacts(m, d, states["blade_3mm_into_glass"][0])
    # joints 1, 3, 5, 7 turn +-2 pi: wrap to (-pi, pi] (same pose), well inside MoveIt's limits
    for q, _ in states.values():
        q[::2] = (q[::2] + np.pi) % (2 * np.pi) - np.pi
    return states


@pytest.fixture
def moveit(ros, out_dir):
    """MoveIt and scene_objects running; yields a function that restarts MoveIt only."""
    with open(out_dir / "scene_objects_moveit.log", "w") as log:
        out = dict(stdout=log, stderr=subprocess.STDOUT)
        launch = ["ros2", "launch", "window_washer_description", "fake_moveit.launch.py", "show_rviz:=false"]
        procs = [start(launch, **out), start(["ros2", "run", "window_washer", "scene_objects"], **out)]

        def restart_moveit():
            stop(procs[0])
            procs[0] = start(launch, **out)

        try:
            yield restart_moveit
        finally:
            for p in reversed(procs):
                stop(p)


def call(node, client, request, tries=10):
    """Service response; asks again after 3 s, since a request sent while move_group restarts is lost."""
    import rclpy
    for _ in range(tries):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=3.0)
        if future.done():
            return future.result()
    raise AssertionError(f"no response from {client.srv_name}")


def test_scene_objects_block_the_arm(ros, moveit, out_dir, request):
    """Objects land in the planning scene as computed; the arm may press the blade a few mm into the glass but not go
    through it, hit the frame, sill or stand, nor fold onto its own base. All of it again after move_group restarts."""
    from moveit_msgs.msg import PlanningSceneComponents, RobotState
    from moveit_msgs.srv import GetPlanningScene, GetStateValidity
    from window_washer_msgs.msg import Window as WindowMsg

    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg

    states = arm_states()       # before waiting on MoveIt: IK failures show up fast
    node = ros.create_node("test_scene_objects")
    request.addfinalizer(node.destroy_node)      # also after a failure: its /window must not reach the next test
    win = Window.from_yaml(simlib.WINDOW_SIM)
    node.create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS).publish(to_msg(win))
    get_scene = node.create_client(GetPlanningScene, "/get_planning_scene")
    validity = node.create_client(GetStateValidity, "/check_state_validity")

    def wait_for_objects():
        """All objects of the planning scene (id -> CollisionObject), once scene_objects has sent them."""
        assert get_scene.wait_for_service(timeout_sec=120), "move_group did not come up"
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        deadline, objects = time.monotonic() + 60, {}
        while time.monotonic() < deadline:
            objects = {o.id: o for o in call(node, get_scene, req).scene.world.collision_objects}
            if OBJECTS <= objects.keys():
                return objects
            time.sleep(1.0)
        raise AssertionError(f"planning scene has {sorted(objects)}")

    def check_states():
        """Every arm state is valid or collides exactly as expected; returns a report."""
        lines = []
        for name, (q, hit) in states.items():
            rs = RobotState()
            rs.joint_state.name = JOINTS
            rs.joint_state.position = [float(x) for x in q]
            res = call(node, validity, GetStateValidity.Request(robot_state=rs, group_name="xarm7"))
            pairs = {tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in res.contacts}
            bodies = sorted({b for pair in pairs for b in pair})
            lines.append(f"{name:22s} valid={res.valid!s:5s} contacts: {', '.join(bodies) or '-'}")
            if hit is None:
                assert res.valid, (name, bodies)
            else:
                assert not res.valid and pairs and all(any(h in pair for h in hit) for pair in pairs), (name, sorted(pairs))
        return lines

    objects = wait_for_objects()
    p = load_params(simlib.CONFIG / "scene_sim.yaml")
    stand_size = p.pop("stand_size")
    for box in window_boxes(win, **p):         # sizes and positions as computed (planning frame world = link_base)
        o = objects[box.name]
        assert np.allclose(o.primitives[0].dimensions, box.size, atol=1e-6), box.name
        pos = o.pose.position
        assert np.allclose([pos.x, pos.y, pos.z], box.position, atol=1e-6), box.name
    assert np.allclose(objects["stand"].primitives[0].dimensions, stand_size)

    lines = [f"planning scene objects: {', '.join(sorted(objects))}", *check_states()]
    (out_dir / "scene_objects_validity.txt").write_text("\n".join(lines) + "\n")

    moveit()                                   # a new move_group starts with an empty scene and allows no contacts
    wait_for_objects()
    check_states()

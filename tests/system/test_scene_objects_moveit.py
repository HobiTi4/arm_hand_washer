"""MoveIt (fake hardware, headless) + scene_objects: the window's frame, sill, glass and the stand block the arm.

Brings up fake_moveit.launch.py with show_rviz:=false (RViz cannot open in the container), starts the
scene_objects node, publishes the scene's window and asks move_group whether arm states collide. Joint states come
from MuJoCo IK in the same scene, so they are known to hit (or not) a given scene geom.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim" / "xarm7_window_head" / "scripts"))
sys.path.insert(0, str(ROOT / "ros_ws" / "src" / "window_washer"))
import simlib  # noqa: E402
from window_washer.scene_objects import load_params, window_boxes  # noqa: E402
from window_washer.window import Window  # noqa: E402

CONFIG = ROOT / "ros_ws" / "src" / "window_washer_description" / "config"
SCENE_XML = ROOT / "sim" / "xarm7_window_head" / "mjcf" / "scene_window.xml"
OBJECTS = {"stand", "window_frame_top", "window_frame_bottom", "window_frame_pos_x", "window_frame_neg_x",
           "window_sill", "window_glass"}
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
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    gx = m.body("window").pos[0]                                    # glass surface, world x
    targets = {  # TCP target, orientation, IK seed, object hit
        "blade_3mm_into_glass": ((gx + 0.003, 0.0, 1.30), R_VERTICAL, SEED_GLASS, None),
        "blade_on_side_bar": ((gx, -0.425, 1.30), R_VERTICAL, SEED_GLASS, "window_frame_pos_x"),
        "blade_into_sill": ((gx - 0.10, 0.0, 0.89), R_DOWN, SEED_SILL, "window_sill"),
        # no "arm link through the glass" case: at glass_x 0.75 m the links cannot reach the glass plane
        "tool_into_stand": ((0.0, -0.13, 0.85), R_SIDE, SEED_STAND, "stand"),
    }
    states = {}
    for name, (p, R, q0, hit) in targets.items():
        q, err = simlib.ik(m, d, "tool_tcp", np.array(p), R, q0=q0)
        assert err < 2e-3, (name, err)
        states[name] = (q, hit)
    # simlib's MoveIt-like collision model must agree with MoveIt: the working pose is free, the old one (wrist
    # folded over the base) collides with the base / stand
    states["work_pose"] = (simlib.WORK_Q.copy(), None)
    states["wrist_folded_on_base"] = (np.array([3.142, 1.624, 0.0, 0.132, 0.0, 0.69, 1.571]), ("link_base", "stand"))
    # the free state is free only thanks to the allowed collision: the rubber is in the glass
    d.qpos[:7] = states["blade_3mm_into_glass"][0]
    mujoco.mj_forward(m, d)
    assert any({m.geom(c.geom1).name, m.geom(c.geom2).name} == {"glass", "tool_rubber"} for c in d.contact[:d.ncon])
    # joints 1, 3, 5, 7 turn +-2 pi: wrap to (-pi, pi] (same pose), well inside MoveIt's limits
    for q, _ in states.values():
        q[::2] = (q[::2] + np.pi) % (2 * np.pi) - np.pi
    return states


def launch(args, log):
    return subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def stop(proc):
    """SIGINT the whole process group (ros2 launch and its nodes), SIGKILL whatever is left."""
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


@pytest.fixture
def moveit(ros, out_dir):
    with open(out_dir / "scene_objects_moveit.log", "w") as log:
        procs = [launch(["ros2", "launch", "window_washer_description", "fake_moveit.launch.py", "show_rviz:=false"],
                        log)]
        procs.append(launch(["ros2", "run", "window_washer", "scene_objects"], log))
        try:
            yield
        finally:
            for p in reversed(procs):
                stop(p)


def call(node, client, request, timeout=30.0):
    import rclpy
    assert client.wait_for_service(timeout_sec=timeout), client.srv_name
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    assert future.done(), client.srv_name
    return future.result()


def test_scene_objects_block_the_arm(ros, moveit, out_dir):
    """Objects land in the planning scene as computed; the arm may press the blade into the glass but not hit
    the frame, sill, glass (with its links) or stand."""
    from moveit_msgs.msg import PlanningSceneComponents, RobotState
    from moveit_msgs.srv import GetPlanningScene, GetStateValidity
    from window_washer_msgs.msg import Window as WindowMsg

    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg

    states = arm_states()       # before waiting on MoveIt: IK failures show up fast
    node = ros.create_node("test_scene_objects")
    win = Window.from_yaml(CONFIG / "window_sim.yaml")
    node.create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS).publish(to_msg(win))
    get_scene = node.create_client(GetPlanningScene, "/get_planning_scene")
    validity = node.create_client(GetStateValidity, "/check_state_validity")
    assert get_scene.wait_for_service(timeout_sec=120), "move_group did not come up"

    req = GetPlanningScene.Request()
    req.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
    deadline, objects = time.monotonic() + 60, {}
    while time.monotonic() < deadline:
        objects = {o.id: o for o in call(node, get_scene, req).scene.world.collision_objects}
        if OBJECTS <= objects.keys():
            break
        time.sleep(1.0)
    assert OBJECTS <= objects.keys(), f"planning scene has {sorted(objects)}"
    p = load_params(CONFIG / "scene_sim.yaml")
    stand_size = p.pop("stand_size")
    for box in window_boxes(win, **p):         # sizes and positions as computed (planning frame world = link_base)
        o = objects[box.name]
        assert np.allclose(o.primitives[0].dimensions, box.size, atol=1e-6), box.name
        pos = o.pose.position
        assert np.allclose([pos.x, pos.y, pos.z], box.position, atol=1e-6), box.name
    assert np.allclose(objects["stand"].primitives[0].dimensions, stand_size)

    lines = [f"planning scene objects: {', '.join(sorted(objects))}"]
    for name, (q, hit) in states.items():
        rs = RobotState()
        rs.joint_state.name = [f"joint{i + 1}" for i in range(7)]
        rs.joint_state.position = [float(x) for x in q]
        res = call(node, validity, GetStateValidity.Request(robot_state=rs, group_name="xarm7"))
        pairs = {tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in res.contacts}
        bodies = sorted({b for pair in pairs for b in pair})
        lines.append(f"{name:22s} valid={res.valid!s:5s} contacts: {', '.join(bodies) or '-'}")
        if hit is None:
            assert res.valid, (name, bodies)
        else:
            hits = (hit,) if isinstance(hit, str) else hit
            assert not res.valid and pairs and all(any(h in pair for h in hits) for pair in pairs), (name, sorted(pairs))
    (out_dir / "scene_objects_validity.txt").write_text("\n".join(lines) + "\n")
    node.destroy_node()

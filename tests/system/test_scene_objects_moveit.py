"""MoveIt (fake hardware, headless) + scene_objects: the window's or board's frame, sill or tray, wall and glass, the stand
and the floor block the arm, also after the kind of the window changes and after move_group restarts.

Brings up fake_moveit.launch.py with show_rviz:=false (RViz cannot open in the container), starts the
scene_objects node, publishes the scene's window and asks move_group whether arm states collide. Joint states come
from MuJoCo IK in the same scene, so they are known to hit (or not) a given scene geom.
"""
import subprocess
import time

import numpy as np
import pytest
import simlib
import yaml
from helpers import start, stop
from make_scene import ScenePaths, make_scene
from window_washer.contact_force import JOINTS
from window_washer.scene_objects import floor_box, load_params, stand_box, window_boxes
from window_washer.strokes import BLADE_LENGTH, DRAG_DEG, tcp_rotation, wipe_strokes
from window_washer.window import Window, matrix_from_quat_xyzw

SCENE = {kind: ScenePaths(simlib.SIM / "mjcf" / f"scene_{kind}.xml", simlib.CONFIG / f"{kind}_sim.yaml",
                          simlib.CONFIG / surroundings)
         for kind, surroundings in (("window", "scene_sim.yaml"), ("board", "board_scene.yaml"))}
HOME_Q = yaml.safe_load((simlib.CONFIG.parents[1] / "window_washer" / "config" / "poc.yaml").read_text())["/**"]["ros__parameters"]["home_q"]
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
        "blade_into_sill": ((gx - 0.10, 0.0, 0.89), R_DOWN, SEED_SILL, ("window_sill", "window_wall_bottom")),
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


def surface_states(paths):
    """The same as arm_states for any scene of make_scene: the blade pressing, too deep, on the sill or tray, and in the
    wall above the frame; on a low stand also on the floor."""
    m, d = simlib.load_scene(paths.mjcf, self_collisions=True)
    base, win, board = d.body("link_base").xpos.copy(), Window.from_yaml(paths.window), "tray" in open(paths.surroundings).read()
    p = load_params(paths.surroundings)
    top = win.height / 2 + p["frame_width"]
    press = tcp_rotation(win, DRAG_DEG)
    down = win.rotation @ np.column_stack([[-1.0, 0, 0], [0, 0, -1], [0, -1, 0]])     # blade along the width, TCP z down
    wall = {"wall"} if board else set()             # the wall around a window (a recess up to the front of the sill) is only in MoveIt
    targets = {  # TCP in window axes (u, v, normal), orientation, MuJoCo geoms hit, MoveIt objects hit
        "blade_3mm_deep": ((0, 0, -0.003), press, {"glass"}, None),
        "blade_20mm_deep": ((0, 0, -0.020), press, {"glass", *wall}, ("window_glass_limit", "window_wall")),
        "blade_on_shelf": ((0, -top - 0.01, 0.04), down, {"board_frame_tray" if board else "sill"},
                           ("window_tray",) if board else ("window_sill", "window_wall_bottom")),
        "blade_above_frame": ((0.1, top + 0.02, -0.03), press, wall, ("window_wall" if board else "window_wall_top",)),
    }
    targets = {name: (base + win.to_frame(u, v) + z * win.normal, *rest) for name, ((u, v, z), *rest) in targets.items()}
    if not board:           # 5 cm off the glass, one end of the blade 2 cm inside the side wall of the recess
        targets["blade_in_side_wall"] = (base + win.to_frame(win.width / 2 + p["frame_width"] + 0.02 - BLADE_LENGTH / 2, 0)
                                         + 0.05 * win.normal, press, set(), ("window_wall_pos_x",))
    if base[2] < 0.8:
        targets["blade_on_floor"] = (np.array([0.45, -0.3, -0.01]), R_DOWN, {"floor"}, ("floor",))
    rng, states = np.random.default_rng(0), {"home": (np.array(HOME_Q), None)}
    for name, (pos, R, geoms, hit) in targets.items():
        for _ in range(300):
            q, err = simlib.ik(m, d, "tool_tcp", pos, R, q0=rng.uniform(-np.pi, np.pi, 7), iters=100, tol=1e-5)
            q[::2] = (q[::2] + np.pi) % (2 * np.pi) - np.pi
            found = simlib.contacts(m, d, q)
            if err < 1e-4 and bool(found) == bool(geoms) and all(geoms & set(pair) for pair in found):
                states[name] = (q, hit)
                break
        assert name in states, f"no arm pose for {name}"
    return states


@pytest.fixture
def moveit(ros, out_dir):
    """MoveIt and scene_objects running; yields functions: restart MoveIt, stop scene_objects, start it with a scene_file."""
    with open(out_dir / "scene_objects_moveit.log", "w") as log:
        out = dict(stdout=log, stderr=subprocess.STDOUT)
        launch = ["ros2", "launch", "window_washer_description", "fake_moveit.launch.py", "show_rviz:=false"]
        procs = [start(launch, **out), start(["ros2", "run", "window_washer", "scene_objects"], **out)]

        def restart_moveit():
            stop(procs[0])
            procs[0] = start(launch, **out)

        def start_scene_objects(scene_file):
            procs[1] = start(["ros2", "run", "window_washer", "scene_objects", "--ros-args", "-p",
                              f"scene_file:={scene_file}"], **out)

        try:
            yield restart_moveit, lambda: stop(procs[1]), start_scene_objects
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


def test_scene_objects_block_the_arm(ros, moveit, out_dir, tmp_path, request):
    """Exactly the objects of the current window land in the planning scene, as computed; the arm may press the blade a few
    mm into the glass but not go through it, hit the frame, sill, tray, wall, stand or floor, nor fold onto its own base.
    First the window; then the board; then another window, tilted, shifted and on a lower stand, with a new scene_objects
    node; and the same after move_group restarts."""
    from moveit_msgs.msg import PlanningSceneComponents, RobotState
    from moveit_msgs.srv import GetPlanningScene, GetStateValidity
    from rcl_interfaces.srv import GetParameters
    from window_washer_msgs.msg import Window as WindowMsg

    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg

    restart_moveit, stop_scene_objects, start_scene_objects = moveit
    moved = make_scene(tmp_path, "window", distance=0.82, width=0.9, height=0.63, center_height=0.31, offset_y=0.17,
                       yaw_deg=11, tilt_deg=-7, stand_height=0.62)
    # before waiting on MoveIt: IK failures show up fast
    states = {"window": arm_states() | surface_states(SCENE["window"]), "board": surface_states(SCENE["board"]),
              "moved": surface_states(moved)}
    node = ros.create_node("test_scene_objects")
    request.addfinalizer(node.destroy_node)      # also after a failure: its /window must not reach the next test
    window_pub = node.create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS)
    get_scene = node.create_client(GetPlanningScene, "/get_planning_scene")
    validity = node.create_client(GetStateValidity, "/check_state_validity")
    lines = []

    def check_objects(paths):
        """Wait until the planning scene has exactly the objects of this scene, where they were computed."""
        assert get_scene.wait_for_service(timeout_sec=120), "move_group did not come up"
        params = load_params(paths.surroundings)
        stand_size = params.pop("stand_size")
        boxes = {b.name: b for b in [*window_boxes(Window.from_yaml(paths.window), **params), stand_box(stand_size),
                                     floor_box(stand_size)]}

        def problems():
            objects = {o.id: o for o in call(node, get_scene, req).scene.world.collision_objects}
            bad = [f"missing or left over: {sorted(boxes.keys() ^ objects.keys())}"] if boxes.keys() != objects.keys() else []
            for name in boxes.keys() & objects.keys():               # planning frame world = link_base
                b, o = boxes[name], objects[name]
                p, r = o.pose.position, o.pose.orientation
                if not (np.allclose(o.primitives[0].dimensions, b.size, atol=1e-6)
                        and np.allclose([p.x, p.y, p.z], b.position, atol=1e-6)
                        and np.allclose(matrix_from_quat_xyzw([r.x, r.y, r.z, r.w]), b.rotation, atol=1e-6)):
                    bad.append(f"{name} is somewhere else")
            return bad

        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        deadline = time.monotonic() + 60
        while bad := problems():
            assert time.monotonic() < deadline, bad
            time.sleep(0.5)
        lines.append(f"planning scene objects: {', '.join(sorted(boxes))}")

    def check_states(states):
        """Every arm state is valid or collides exactly as expected."""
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

    try:
        assert get_scene.wait_for_service(timeout_sec=120), "move_group did not come up"
        planner = GetParameters.Request(names=["ompl.xarm7.longest_valid_segment_fraction"])       # tool.planner_setting
        parameters = node.create_client(GetParameters, "/move_group/get_parameters")
        assert call(node, parameters, planner).values[0].double_value == 0.001
        for kind in ("window", "board"):
            window_pub.publish(to_msg(Window.from_yaml(SCENE[kind].window)))
            check_objects(SCENE[kind])
            check_states(states[kind])

        # the new process finds the objects of the board and the old stand in the scene of move_group
        stop_scene_objects()
        window_pub.publish(to_msg(Window.from_yaml(moved.window)))
        start_scene_objects(moved.surroundings)
        check_objects(moved)
        restart_moveit()                           # a new move_group starts with an empty scene and allows no contacts
        check_objects(moved)
        check_states(states["moved"])
    finally:
        (out_dir / "scene_objects_validity.txt").write_text("\n".join(lines) + "\n")

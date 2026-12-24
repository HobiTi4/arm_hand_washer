"""The lane planner asks the real MoveIt (fake hardware, headless) for collisions, as on the arm: scene window, dry run
and contact. Every sample of the planned lanes is valid for MoveIt, also those the planner did not check, and so is home_q."""
from pathlib import Path
import subprocess
import time

import numpy as np
import pytest
import simlib
import yaml
from helpers import start, stop
from window_washer.contact_force import JOINTS
from window_washer.kinematics import ArmKinematics
from window_washer.lane_planner import plan_wipe
from window_washer.window import Window


@pytest.fixture
def validity(ros, out_dir):
    """are_valid(list of q) -> list of bool from move_group, with the scene's window and stand in its planning scene."""
    from moveit_msgs.msg import PlanningSceneComponents, RobotState
    from moveit_msgs.srv import GetPlanningScene, GetStateValidity
    from window_washer_msgs.msg import Window as WindowMsg

    from window_washer.window_msg import WINDOW_QOS, WINDOW_TOPIC, to_msg

    with open(out_dir / "lane_planner_moveit.log", "w") as log:
        out = dict(stdout=log, stderr=subprocess.STDOUT)
        procs = [start(["ros2", "launch", "window_washer_description", "fake_moveit.launch.py", "show_rviz:=false"], **out),
                 start(["ros2", "run", "window_washer", "scene_objects"], **out)]
        node = ros.create_node("test_lane_planner")
        try:
            node.create_publisher(WindowMsg, WINDOW_TOPIC, WINDOW_QOS).publish(to_msg(Window.from_yaml(simlib.WINDOW_SIM)))
            scene = node.create_client(GetPlanningScene, "/get_planning_scene")
            check = node.create_client(GetStateValidity, "/check_state_validity")
            assert scene.wait_for_service(timeout_sec=120) and check.wait_for_service(timeout_sec=30), "no move_group"

            def call(client, *requests):
                futures = [client.call_async(r) for r in requests]
                for f in futures:
                    ros.spin_until_future_complete(node, f, timeout_sec=30)
                return [f.result() for f in futures]

            names = GetPlanningScene.Request()
            names.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
            deadline, objects = time.monotonic() + 60, set()
            while not {"window_sill", "window_glass", "stand"} <= objects:
                assert time.monotonic() < deadline, f"planning scene has {objects}"
                objects = {o.id for o in call(scene, names)[0].scene.world.collision_objects}
                time.sleep(0.2)

            def are_valid(qs):
                rs = [RobotState() for _ in qs]
                for r, q in zip(rs, qs, strict=True):
                    r.joint_state.name, r.joint_state.position = JOINTS, [float(x) for x in q]
                requests = [GetStateValidity.Request(robot_state=r, group_name="xarm7") for r in rs]
                return [a.valid for i in range(0, len(rs), 8) for a in call(check, *requests[i:i + 8])]   # queue depth 10

            yield are_valid
        finally:
            node.destroy_node()
            for p in reversed(procs):
                stop(p)


def test_plans_made_with_moveit_are_valid_for_moveit(validity, out_dir):
    assert validity([simlib.WORK_Q, simlib.FOLDED_Q]) == [True, False]
    poc = Path(__file__).resolve().parents[2] / "ros_ws" / "src" / "window_washer" / "config" / "poc.yaml"
    home = np.array(yaml.safe_load(poc.read_text())["/**"]["ros__parameters"]["home_q"])
    assert all(validity([home, *(home + np.random.default_rng(0).uniform(-0.1, 0.1, (30, 7)))]))
    arm, win, lines = ArmKinematics(simlib.TOOL_XML), Window.from_yaml(simlib.WINDOW_SIM), []
    for press_depth, least in ((0.005, 0.85), (-0.05, 0.82)):
        calls, t0 = [], time.monotonic()
        plan = plan_wipe(win, lambda q: calls.append(0) or validity([q])[0], arm, press_depth, 0.04, home)  # noqa: B023
        lines.append(f"press_depth {press_depth:+.3f}: coverage {plan.coverage:.3f}, {time.monotonic() - t0:.1f} s, "
                     f"{len(calls)} validity calls; {'; '.join(plan.notes)}")
        assert len(plan.lanes) == 4 and plan.coverage >= least, lines
        for lane in plan.lanes:
            assert np.all(validity(lane.q)), f"lane u={lane.u:.3f}: MoveIt rejects a sample between the checked ones"
    (out_dir / "lane_planner_moveit.txt").write_text("\n".join(lines) + "\n")

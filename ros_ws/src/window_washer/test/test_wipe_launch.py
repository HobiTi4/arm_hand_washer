"""wipe.launch.py: what it would start and with which values. The description is only evaluated: NO process is started, so the
branch of the real arm can be checked as well (its address here is from a range that is reserved for documentation)."""
import os
import tempfile
from types import SimpleNamespace

import pytest
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import ExecuteLocal
from launch.launch_description_sources.python_launch_file_utilities import load_python_launch_file_as_module
from launch.utilities import perform_substitutions
from launch_ros.actions import Node
from launch_ros.substitutions import ExecutableInPackage

SHARE = get_package_share_directory("window_washer")
DESCRIPTION = get_package_share_directory("window_washer_description")
ADDRESS = "192.0.2.7"
PLACE = tempfile.mkdtemp()                                      # a scene made for the place, as by make_scene.py
for name in ("scene.xml", "window.yaml", "surroundings.yaml"):
    open(os.path.join(PLACE, name), "w").close()
REAL = dict(arm="real", robot_ip=ADDRESS, window="camera", rviz="false", scene=PLACE)
DRIVER = ("/joint_states", "/xarm/joint_states")
JOINT_STATE_USERS = {"contact_monitor", "safety_monitor", "run_recorder", "wipe_scenario"}
REQUIRED = {"contact_monitor", "safety_monitor", "wipe_scenario"}


def parameters_of(cmd):
    """Merged parameters of all --params-file arguments of a command line."""
    values = {}
    for flag, value in zip(cmd, cmd[1:], strict=False):
        if flag == "--params-file":
            with open(value) as f:
                for section in yaml.full_load(f).values():             # launch writes tuples too
                    values.update(section["ros__parameters"])
    return values


@pytest.fixture(autouse=True)
def executables_need_not_exist(monkeypatch):
    """The whole launch file is checked, also nodes whose PRs are not merged yet."""
    monkeypatch.setattr(ExecutableInPackage, "perform", lambda self, context: "/".join(
        perform_substitutions(context, s) for s in (self.package, self.executable)))


def would_start(memory=8.0, missing="", other_arm=False, **arguments):
    """{executable, or name of a bash command: command line, node name, parameters, required, remappings} of all processes that
    `ros2 launch window_washer wipe.launch.py` starts on a computer with `memory` GB free, where an arm already runs (other_arm)
    or not, with a version of the package that has all nodes but `missing`."""
    context = LaunchContext()
    context.launch_configurations.update(arguments)
    context.extend_locals({"ros_specific_arguments": {"name": "", "ns": ""}})       # Node.execute would fill them in
    found = {}

    def walk(entity):
        if not isinstance(entity, ExecuteLocal):                # visiting a process action would start it
            for e in entity.visit(context) or []:
                walk(e)
        elif entity.condition is None or entity.condition.evaluate(context):
            if isinstance(entity, Node):
                entity._perform_substitutions(context)
            cmd = [perform_substitutions(context, part) for part in entity.cmd]
            found[cmd[3] if cmd[0] == "bash" else os.path.basename(cmd[0])] = SimpleNamespace(
                cmd=cmd, node_name=getattr(entity, "node_name", None), parameters=parameters_of(cmd), required=bool(entity._ExecuteLocal__on_exit),
                remappings=getattr(entity, "expanded_remapping_rules", None) or [])
    launch_file = load_python_launch_file_as_module(os.path.join(SHARE, "launch", "wipe.launch.py"))
    launch_file.available_memory, launch_file.arm_running = lambda: memory, lambda: other_arm
    launch_file.installed = lambda executable: executable != missing
    walk(launch_file.generate_launch_description())
    return found


def test_defaults_are_a_simulated_dry_run():
    p = would_start()
    assert {"mujoco_arm", "move_group", "rviz2", "window_source", "scene_objects", "run_recorder"} | REQUIRED <= set(p)
    assert not {"ros2_control_node", "go_home", "realsense2_camera_node", "sim_camera", "perception", "window_gate"} & set(p)
    assert p["mujoco_arm"].parameters["scene_xml"] == f"{DESCRIPTION}/mjcf/scene_window.xml"
    assert p["window_source"].parameters["window_file"] == f"{DESCRIPTION}/config/window_sim.yaml"
    assert p["wipe_scenario"].parameters["press_depth"] < 0 and p["wipe_scenario"].parameters["window_from"] == "topic"
    assert {name for name in p if p[name].required} == REQUIRED
    assert not any(DRIVER in v.remappings for v in p.values())


def test_the_real_arm_gets_the_address_the_camera_driver_and_the_joint_states_of_its_driver():
    p = would_start(**REAL)
    assert f'robot_ip">R{ADDRESS}<' in str(p["ros2_control_node"].parameters["robot_description"])
    assert "UFRobotSystemHardware" in str(p["ros2_control_node"].parameters["robot_description"])
    # nothing simulated may run next to the arm, and nobody but the scenario may send it a motion
    assert not {"mujoco_arm", "sim_camera", "window_source", "go_home", "rviz2"} & set(p)
    for name in JOINT_STATE_USERS | {"perception"}:
        assert DRIVER in p[name].remappings, name
    assert DRIVER not in p["move_group"].remappings
    # goals that do not come from the executor are limited as well, or the launch ends
    assert "/xarm7_traj_controller" in p["limit_path_error"].cmd[2] and p["limit_path_error"].required
    # DRIVER is what the driver publishes: the source of xarm_ros2's own joint_state_publisher
    assert list(p["joint_state_publisher"].parameters["source_list"]) == ["xarm/joint_states"]
    camera = p["realsense2_camera_node"]
    assert camera.parameters["align_depth.enable"] is True and camera.node_name == "/camera/camera"
    assert camera.parameters["rgb_camera.color_profile"] == "1280x720x15"
    assert p["perception"].parameters["segmentation"] == "onnx"
    assert p["wipe_scenario"].parameters["window_from"] == "camera" and "window_gate" in p
    for name in ("scene_objects", "wipe_scenario"):             # what MoveIt's scene gets, and what the executor expects in it
        assert p[name].parameters["scene_file"] == f"{PLACE}/surroundings.yaml"


def test_the_real_arm_with_a_measured_window_starts_exactly_this():
    p = would_start(**{**REAL, "window": "manual"}, manual_kind="window", manual_distance="0.8")
    assert set(p) == {
        "ros2_control_node", "spawner", "limit_path_error", "joint_state_publisher", "robot_state_publisher", "static_transform_publisher",
        "move_group",                                                                                       # the arm and MoveIt
        "window_manual", "scene_objects", "contact_monitor", "safety_monitor", "run_recorder", "wipe_scenario"}
    assert "xarm7_traj_controller" in p["spawner"].cmd
    assert p["wipe_scenario"].parameters["window_from"] == "topic" and DRIVER in p["wipe_scenario"].remappings
    assert p["wipe_scenario"].parameters["press_depth"] == -0.05               # a dry run unless the operator says otherwise
    assert p["window_manual"].parameters["manual_distance"] == 0.8


def test_rviz_has_no_execute_button_and_does_not_end_the_run():
    rviz = would_start(**{**REAL, "rviz": "true"})["rviz2"]
    assert not rviz.required
    assert "other_geometry_link" in str(rviz.parameters["robot_description"])        # the arm with the tool
    cmd = rviz.cmd
    with open(cmd[cmd.index("-d") + 1]) as f:
        displays = [d["Class"] for d in yaml.safe_load(f)["Visualization Manager"]["Displays"]]
    assert "moveit_rviz_plugin/PlanningScene" in displays and "moveit_rviz_plugin/MotionPlanning" not in displays


@pytest.mark.parametrize("arguments, reason", [
    (dict(REAL, window="sim"), "window:=sim"),
    (dict(arm="real", robot_ip=ADDRESS), "window:=sim"),                    # sim is the default
    (dict(REAL, robot_ip=""), "robot_ip"),
    (dict(robot_ip=ADDRESS), "only for arm:=real"),
    (dict(REAL, memory=1.9), "1.9 GB of memory"),
    (dict(REAL, missing="safety_monitor"), "no safety_monitor"),
    (dict(REAL, scene="window"), "make_scene.py"),
    (dict(REAL, scene="board"), "make_scene.py"),
    (dict(REAL, segmentation="oracle"), "segmentation:=oracle"),
    (dict(REAL, other_arm=True), "already running"),
    (dict(arm="fake", other_arm=True), "already running"),
    (dict(window="manual", manual_kind="board"), "made for a window"),
    (dict(press_dept="0.005"), "press_dept"),                               # ros2 launch itself ignores a mistyped name
    (dict(press_depth="0,005"), "press_depth"),
    (dict(scene="/nowhere"), "/nowhere/scene.xml"),
    (dict(arm="mujuco"), "mujuco"),
])
def test_wrong_arguments_start_nothing(arguments, reason):
    with pytest.raises(Exception, match=reason):
        would_start(**arguments)


def test_parameters_command_line_above_file_above_poc_yaml(tmp_path):
    changes = tmp_path / "poc.yaml"
    changes.write_text("/**:\n  ros__parameters:\n    press_depth: -0.02\n    max_contact_force: 25\n    home_q: [0, -0.6, 0, 1.3, 1, 1.3, 0]\n")
    p = would_start(params_file=str(changes), press_depth="0")
    for name in REQUIRED | {"run_recorder", "mujoco_arm"}:
        v = p[name].parameters
        # integers became decimal numbers: ROS would refuse them
        assert (v["press_depth"], v["max_contact_force"], v["home_q"][0]) == (0.0, 25.0, 0.0), name
        assert {type(x) for x in (v["press_depth"], v["max_contact_force"], *v["home_q"])} == {float}, name
        assert v["max_tcp_speed"] == 0.05, name                             # not in the file: as in poc.yaml


@pytest.mark.parametrize("text, reason", [
    ("/**:\n  ros__parameters:\n    max_contact_forse: 25.0\n", "max_contact_forse"),
    ("/**:\n  ros__parameters:\n    max_contact_force: a lot\n", "max_contact_force"),
    ("safety_monitor:\n  ros__parameters:\n    max_contact_force: 25.0\n", "safety_monitor"),
])
def test_a_wrong_parameter_file_starts_nothing(tmp_path, text, reason):
    (tmp_path / "poc.yaml").write_text(text)
    with pytest.raises(RuntimeError, match=reason):
        would_start(params_file=str(tmp_path / "poc.yaml"))


def test_a_simulated_run_works_without_a_node_that_does_not_exist_yet():
    assert set(would_start()) - set(would_start(missing="wipe_scenario")) == {"wipe_scenario"}


def test_an_empty_parameter_file_changes_nothing(tmp_path):
    (tmp_path / "poc.yaml").write_text("/**:\n  ros__parameters:\n    # press_depth: 0.005\n")
    assert would_start(params_file=str(tmp_path / "poc.yaml"))["safety_monitor"].parameters["max_contact_force"] == 35.0


def test_a_board_a_folder_of_make_scene_and_the_simulated_camera(tmp_path):
    p = would_start(scene="board", window="camera")
    assert p["mujoco_arm"].parameters["scene_xml"] == p["sim_camera"].parameters["scene_xml"] == f"{DESCRIPTION}/mjcf/scene_board.xml"
    assert p["scene_objects"].parameters["scene_file"] == f"{DESCRIPTION}/config/board_scene.yaml"
    assert "window_source" not in p and "realsense2_camera_node" not in p
    assert p["perception"].parameters["segmentation"] == "oracle"
    assert {name for name in p if p[name].required} == REQUIRED | {"sim_camera", "perception", "window_gate"}
    assert would_start(window="camera", segmentation="onnx")["perception"].parameters["segmentation"] == "onnx"

    for name in ("scene.xml", "window.yaml", "surroundings.yaml"):
        (tmp_path / name).touch()
    p = would_start(scene=str(tmp_path))
    assert p["mujoco_arm"].parameters["scene_xml"] == f"{tmp_path}/scene.xml"
    assert p["window_source"].parameters["window_file"] == f"{tmp_path}/window.yaml"
    assert p["scene_objects"].parameters["scene_file"] == f"{tmp_path}/surroundings.yaml"


def test_the_manual_window_gets_its_values():
    p = would_start(scene="board", window="manual", manual_kind="board", manual_distance="0.8", manual_offset_left="0", manual_yaw_deg="-3")
    v = p["window_manual"].parameters
    assert (v["manual_kind"], v["manual_distance"], v["manual_offset_left"], v["manual_yaw_deg"]) == ("board", 0.8, 0.0, -3.0)
    assert p["window_manual"].required and "window_source" not in p


def test_the_fake_arm_is_brought_to_home_q():
    p = would_start(arm="fake")
    assert {"ros2_control_node", "limit_path_error"} <= set(p) and "mujoco_arm" not in p
    assert "UFRobotFakeSystemHardware" in str(p["ros2_control_node"].parameters["robot_description"])
    goal = yaml.safe_load(p["go_home"].cmd[-1])
    assert goal["trajectory"]["points"][0]["positions"] == p["safety_monitor"].parameters["home_q"]

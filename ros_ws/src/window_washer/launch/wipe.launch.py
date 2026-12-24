"""Everything for one wiping run: the arm (simulated or real) with MoveIt, the source of /window, the watchers, the scenario.

    ros2 launch window_washer wipe.launch.py                                  # simulated arm and window, 5 cm off the glass
    ros2 launch window_washer wipe.launch.py scene:=board press_depth:=0.005  # simulated whiteboard, with contact
    ros2 launch window_washer wipe.launch.py --show-args                      # all arguments

arm:=real MOVES THE REAL ARM: only a person standing at the emergency stop starts it, never automation or Claude.
The arm waits for the operator: nothing moves before START_SERVICE (topics.py) is called.
"""
import importlib.util
import os
import time

import rclpy
import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.logging import get_logger, launch_config
from launch_ros.actions import Node
from rclpy.signals import SignalHandlerOptions

from window_washer.topics import JOINT_STATES_TOPIC, TRAJECTORY_ACTION

# On the real arm /joint_states comes from a joint_state_publisher that repeats the last values for ever, with new time
# stamps, when the arm's driver has died. Our nodes listen to the driver itself, which then falls silent; MoveIt keeps the other.
DRIVER_JOINT_STATES_TOPIC = "/xarm/joint_states"

# A computer without free memory freezes, and the motion with it. MoveIt, RViz and our nodes take 1-1.5 GB.
MIN_MEMORY = 2.0        # [GB]

# To see an arm that already runs takes up to 3.3 s on a busy computer (measured): DDS announces itself only every 3 s
DISCOVERY = 8.0         # [s]

DESCRIPTION = get_package_share_directory("window_washer_description")
CONFIG = os.path.join(get_package_share_directory("window_washer"), "config")
POC = os.path.join(CONFIG, "poc.yaml")
SCENES = {"window": ("mjcf/scene_window.xml", "config/window_sim.yaml", "config/scene_sim.yaml"),
          "board": ("mjcf/scene_board.xml", "config/board_sim.yaml", "config/board_scene.yaml")}

# parameters of poc.yaml that are also launch arguments
PARAMETERS = {"press_depth": "[m] behind the surface; negative = that far off it, without contact",
              "stop_at_corners": "true: a dry run stops in each corner of the surface until the next start, to measure the distance",
              **{f"manual_{name}": "for window:=manual, see poc.yaml" for name in
                 ("kind", "distance", "offset_left", "center_height", "width", "height", "yaw_deg", "tilt_deg")}}
ARGUMENTS = [
    DeclareLaunchArgument("arm", default_value="mujoco", choices=["mujoco", "fake", "real"],
                          description="mujoco: simulated with contact forces; fake: simulated without; real: MOVES THE REAL ARM"),
    DeclareLaunchArgument("window", default_value="sim", choices=["sim", "manual", "camera"],
                          description="sim: as in the scene; manual: measured by hand (manual_*); camera: found by perception"),
    DeclareLaunchArgument("scene", default_value="window",
                          description="window, board or a folder written by make_scene.py: the simulated world; for every arm the "
                                      "sizes of frame, sill or tray and stand that MoveIt avoids. The real arm needs a folder"),
    DeclareLaunchArgument("segmentation", default_value="", choices=["", "oracle", "onnx"],
                          description="for window:=camera. oracle: exact labels of the simulated camera; onnx: the trained model. "
                                      "Default: oracle in simulation, onnx on the real arm"),
    DeclareLaunchArgument("params_file", default_value="",
                          description="file like config/poc.yaml with the parameters to change, the others keep their values"),
    DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
    DeclareLaunchArgument("robot_ip", default_value="", description="controller of the arm, for arm:=real; no default on purpose"),
    *(DeclareLaunchArgument(name, default_value="", description=text) for name, text in PARAMETERS.items())]


_spec = importlib.util.spec_from_file_location("tool", os.path.join(DESCRIPTION, "launch", "tool.py"))
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def installed(executable):
    return os.path.isfile(os.path.join(get_package_prefix("window_washer"), "lib", "window_washer", executable))


def available_memory():
    """[GB] that programs can still take on this computer."""
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1e6


def arm_running():
    """Does an arm, simulated or real, already run where this launch would start (another terminal of the same container)? Both
    would get the same goals."""
    get_logger("wipe").info(f"checking for {DISCOVERY:.0f} s that no other arm runs here ...")
    context = rclpy.Context()
    # args=[]: otherwise rclpy takes the launch arguments of the command line (window:=manual) for remap rules
    rclpy.init(args=[], context=context, signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("wipe_launch_check", context=context)
    try:
        end = time.monotonic() + DISCOVERY
        while time.monotonic() < end:
            if node.count_services(f"{TRAJECTORY_ACTION}/_action/send_goal") or node.count_publishers(JOINT_STATES_TOPIC):
                return True
            time.sleep(0.1)
        return False
    finally:
        node.destroy_node()
        rclpy.shutdown(context=context)


def scene_files(scene):
    """(MuJoCo scene, its true window, its surroundings) of a scene of this repository or a folder of make_scene.py."""
    folder, names = (DESCRIPTION, SCENES[scene]) if scene in SCENES else (scene, ("scene.xml", "window.yaml", "surroundings.yaml"))
    paths = [os.path.join(os.path.abspath(folder), name) for name in names]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise RuntimeError(f"scene:={scene}: no file {', '.join(missing)}")
    return paths


def like(default, value, name):
    """value with the type of the default: ROS refuses 0 where it expects 0.0."""
    if isinstance(default, list) and isinstance(value, list):
        return [like(default[0], v, name) for v in value]
    if isinstance(default, float) and type(value) is int:
        return float(value)
    if type(value) is not type(default):
        raise RuntimeError(f"{name}: {value!r} is not a {type(default).__name__} (decimal point, no comma: 0.005)")
    return value


def merged_parameters(args):
    """poc.yaml with the changes of params_file and, above them, of the command line. A name that poc.yaml does not have is
    an error: ROS would ignore it silently, and somebody relies on that limit."""
    with open(POC) as f:
        parameters = yaml.safe_load(f)["/**"]["ros__parameters"]
    changes = {}
    if args["params_file"]:
        with open(args["params_file"]) as f:
            sections = yaml.safe_load(f) or {}
        if set(sections) - {"/**"}:
            raise RuntimeError(f"{args['params_file']}: only the section /** is supported, not {', '.join(set(sections) - {'/**'})}")
        changes = (sections.get("/**") or {}).get("ros__parameters") or {}
    changes = {**changes, **{name: yaml.safe_load(args[name]) for name in PARAMETERS if args[name]}}
    unknown = set(changes) - set(parameters)
    if unknown:
        raise RuntimeError(f"unknown parameters: {', '.join(sorted(unknown))}. {POC} has all of them")
    return {**parameters, **{name: like(parameters[name], value, name) for name, value in changes.items()}}


def include(launch_file, **arguments):
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(DESCRIPTION, "launch", launch_file)),
                                    launch_arguments=arguments.items())


def check_arguments(args):
    """RuntimeError with the reason if this combination must not start."""
    unknown = set(args) - {a.name for a in ARGUMENTS}
    if unknown:                                                 # ros2 launch would ignore a mistyped name
        raise RuntimeError(f"unknown arguments: {', '.join(sorted(unknown))}, see --show-args")
    if args["arm"] != "real":
        if args["robot_ip"]:
            raise RuntimeError("robot_ip is only for arm:=real")
        return
    if args["window"] == "sim":
        raise RuntimeError("window:=sim is the window of the simulation. For the real arm: window:=camera or window:=manual")
    if not args["robot_ip"]:
        raise RuntimeError("arm:=real needs the address of the controller, robot_ip:=...")
    if args["scene"] in SCENES:
        raise RuntimeError(f"scene:={args['scene']} has the stand, frame and sill of the simulation, MoveIt would avoid the wrong things. "
                           "Make the scene of this place with make_scene.py, then scene:=<its folder>")
    if args["segmentation"] == "oracle":
        raise RuntimeError("segmentation:=oracle exists only for the simulated camera")
    memory = available_memory()
    if memory < MIN_MEMORY:
        raise RuntimeError(f"only {memory:.1f} GB of memory are free, the real arm needs {MIN_MEMORY:.0f} GB: a computer that freezes "
                           "makes the arm jump. Close other programs and start again")


def rviz_actions(context):
    """Our own RViz instead of the one of xarm_ros2: that one ends the whole run when its window is closed or cannot open."""
    if context.launch_configurations["rviz"] == "false":
        return []
    config = tool.simulated_moveit_config(context)              # RViz needs only the shape of the arm, the same for every arm:=
    return [Node(package="rviz2", executable="rviz2", name="rviz2", output="log", arguments=["-d", os.path.join(CONFIG, "wipe.rviz")],
                 parameters=[config.robot_description, config.robot_description_semantic])]


def arm_actions(args, scene_xml, params_file, home_q):
    """The arm with its controller and MoveIt."""
    if args["arm"] == "real":
        return [include("real_moveit.launch.py", robot_ip=args["robot_ip"], show_rviz="false")]
    if args["arm"] == "mujoco":
        return [include("mujoco_moveit.launch.py", scene_xml=scene_xml, params_file=params_file, show_rviz="false")]
    # fake hardware starts with all joints at 0, where the blade is inside the stand: bring it to home_q
    joints = [f"joint{i}" for i in range(1, 8)]
    home = {"trajectory": {"joint_names": joints, "points": [{"positions": home_q, "time_from_start": {"sec": 3}}]},
            "path_tolerance": [{"name": j, "position": 10.0} for j in joints]}         # a slow computer must not end this one
    return [include("fake_moveit.launch.py", show_rviz="false"), tool.limit_path_error(),
            # refused until the controller is active. Accepted once is enough: a later motion replaces this one
            ExecuteProcess(cmd=["bash", "-c", 'until ros2 action send_goal "$@" | grep "Goal accepted"; do sleep 1; done', "go_home",
                                TRAJECTORY_ACTION, "control_msgs/action/FollowJointTrajectory",
                                yaml.safe_dump(home, default_flow_style=True)], output="log")]


def window_actions(args, node, scene_xml, window_file):
    """The one source of /window. node: see setup."""
    if args["window"] == "sim":
        return [node("window_source", window_file=window_file)]
    if args["window"] == "manual":
        return [node("window_manual", required=True)]
    if args["arm"] == "real":
        # 16:9 = the whole view of the colour camera, what the model was trained on
        camera = Node(package="realsense2_camera", executable="realsense2_camera_node", namespace="camera", name="camera", output="screen",
                      parameters=[{"align_depth.enable": True, "rgb_camera.color_profile": "1280x720x15",
                                   "depth_module.depth_profile": "848x480x15"}])
        segmentation = "onnx"
    else:
        camera = node("sim_camera", required=True, scene_xml=scene_xml)
        segmentation = args["segmentation"] or "oracle"
    # required: without them the arm would visit all view poses for nothing (the driver of the real camera reconnects by itself)
    return [camera, node("perception", required=True, segmentation=segmentation), node("window_gate", required=True)]


def check_kind(args, manual_kind, surroundings):
    """scene_objects takes the simulation's sizes for a kind that the scene is not made for."""
    with open(surroundings) as f:
        kind = "board" if "tray" in (yaml.safe_load(f) or {}) else "window"
    if args["window"] == "manual" and manual_kind and manual_kind != kind:
        raise RuntimeError(f"manual_kind:={manual_kind}, but scene:={args['scene']} is made for a {kind}")


def setup(context):
    args = dict(context.launch_configurations)
    check_arguments(args)
    real = args["arm"] == "real"
    scene_xml, window_file, surroundings = scene_files(args["scene"])
    parameters = merged_parameters(args)
    check_kind(args, parameters["manual_kind"], surroundings)
    if arm_running():
        raise RuntimeError(f"an arm is already running here (somebody offers {TRAJECTORY_ACTION} or publishes {JOINT_STATES_TOPIC}): "
                           "stop it first")
    params_file = os.path.join(launch_config.log_dir, "wipe_parameters.yaml")
    with open(params_file, "w") as f:
        yaml.safe_dump({"/**": {"ros__parameters": parameters}}, f)

    def node(executable, required=False, **own_parameters):
        """A node of this package. required: without it nobody may go on, the launch ends and with it every motion."""
        if not installed(executable):                           # its PR is not merged yet
            if real:
                raise RuntimeError(f"this version has no {executable}: it is not ready for the real arm")
            return LogInfo(msg=f"WARNING: this version has no {executable}, the run is incomplete")
        return Node(package="window_washer", executable=executable, output="screen",
                    parameters=[params_file, own_parameters] if own_parameters else [params_file],
                    remappings=[(JOINT_STATES_TOPIC, DRIVER_JOINT_STATES_TOPIC)] if real else [],
                    on_exit=tool.end_launch(f"{executable} ended") if required else None)

    return [LogInfo(msg=f"parameters of this run: {params_file}"),
            *arm_actions(args, scene_xml, params_file, parameters["home_q"]),
            *window_actions(args, node, scene_xml, window_file),
            node("scene_objects", scene_file=surroundings),
            node("contact_monitor", required=True, log_period=10.0),    # [s] or its log hides everything else
            node("safety_monitor", required=True),
            node("run_recorder"),
            node("wipe_scenario", required=True, scene_file=surroundings, window_from="camera" if args["window"] == "camera" else "topic"),
            *rviz_actions(context)]


def generate_launch_description():
    return LaunchDescription([*ARGUMENTS, OpaqueFunction(function=setup)])

"""The arm (simulated or real) with MoveIt, the stand and the floor, for arm_move.py. Started by move.sh.

arm:=real MOVES THE REAL ARM: only a person standing at the emergency stop starts it, never automation or Claude.
"""
import importlib.util
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.logging import launch_config
from launch_ros.actions import Node

SETUP = "/data/log/arm_setup.yaml"  # read by arm_move.py and arm_guard.py; move.sh removes the old one
_spec = importlib.util.spec_from_file_location(
    "wipe_launch", os.path.join(get_package_share_directory("window_washer"), "launch", "wipe.launch.py"))
wipe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wipe)

# Only its shape, a cylinder around it [m]: with add_gripper the driver talks to the gripper, and one that does not answer (another
# make, no cable) is error C19, which ends the control of the arm.
GRIPPER = {"add_other_geometry": "true", "geometry_type": "cylinder", "geometry_height": "0.2", "geometry_radius": "0.1"}

ARGUMENTS = [
    DeclareLaunchArgument("arm", default_value="fake", choices=["fake", "real"], description="real: MOVES THE REAL ARM"),
    DeclareLaunchArgument("robot_ip", default_value="", description="controller of the arm, for arm:=real"),
    DeclareLaunchArgument("tool", default_value="", choices=["", "none", "gripper", "squeegee"],
                          description="what is on the flange, only its shape counts (gripper: 20 cm long, 20 cm across). The real arm has no default"),
    DeclareLaunchArgument("stand", default_value="", description="what the arm stands on, [m] along x,y,z: 0.3,0.3,1.0. A table: "
                                                                 "its size, as if the arm stood in its middle. Needed for arm:=real"),
    DeclareLaunchArgument("room", default_value="", description="free space from the axis of the base [m]: ahead,behind,left,right,up; "
                                                                "the arm stays inside. Not given = nothing is known about walls"),
    DeclareLaunchArgument("rviz", default_value="false", choices=["true", "false"])]


def metres(name, text, example):
    try:
        size = [float(x) for x in text.split(",")]
    except ValueError:
        size = []
    if len(size) != len(example.split(",")) or not all(0.05 <= x <= 5 for x in size):
        raise RuntimeError(f"{name}:={text}: sizes in metres are needed, like {name}:={example}")
    return size


def setup(context):
    args = dict(context.launch_configurations)
    unknown = set(args) - {a.name for a in ARGUMENTS}
    if unknown:
        raise RuntimeError(f"unknown arguments: {', '.join(sorted(unknown))}")
    real = args["arm"] == "real"
    if real != bool(args["robot_ip"]):
        raise RuntimeError("arm:=real and robot_ip:=... belong together")
    if real and not (args["tool"] and args["stand"]):
        raise RuntimeError("the real arm needs tool:=none, gripper or squeegee, and stand:=x,y,z in metres")
    if real and wipe.available_memory() < wipe.MIN_MEMORY:
        raise RuntimeError(f"less than {wipe.MIN_MEMORY:.0f} GB of memory are free: a computer that freezes makes the arm jump")
    if wipe.arm_running():
        raise RuntimeError("an arm is already running here: stop it first")

    with open(os.path.join(wipe.DESCRIPTION, "config", "scene_sim.yaml")) as f:
        scene = {**yaml.safe_load(f), "stand": {"size": metres("stand", args["stand"] or "0.3,0.3,1.0", "0.3,0.3,1.0")}}
    scene_file = os.path.join(launch_config.log_dir, "arm_scene.yaml")
    with open(scene_file, "w") as f:
        yaml.safe_dump(scene, f)
    with open(wipe.POC) as f:
        home_q = yaml.safe_load(f)["/**"]["ros__parameters"]["home_q"]
    with open(SETUP + ".new", "w") as f:
        yaml.safe_dump({"real": real, "tool": args["tool"] or "none",
                        "room": metres("room", args["room"], "1.2,0.5,0.7,0.6,1.2") if args["room"] else None,
                        "scene_file": scene_file, "start": None if real else home_q,
                        "joint_states": wipe.DRIVER_JOINT_STATES_TOPIC if real else wipe.JOINT_STATES_TOPIC}, f)
    os.replace(SETUP + ".new", SETUP)

    tool = {"none": {}, "gripper": GRIPPER, "squeegee": wipe.tool.tool_launch_arguments()}[args["tool"] or "none"]
    launch_file = f"_robot_moveit_{'realmove' if real else 'fake'}.launch.py"
    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("xarm_moveit_config"), "launch", launch_file)),
        launch_arguments={"dof": "7", "robot_type": "xarm", "show_rviz": args["rviz"], "no_gui_ctrl": "true", **tool,
                          **({"robot_ip": args["robot_ip"]} if real else {})}.items())
    # fake hardware starts with all joints at 0, where a tool is inside the stand: wipe.launch.py knows how to bring it to home_q
    after = [wipe.tool.limit_path_error()] if real else wipe.arm_actions({"arm": "fake"}, "", "", home_q)[1:]
    return [wipe.tool.planner_setting(), moveit, *after,
            Node(package="window_washer", executable="scene_objects", output="screen", parameters=[{"scene_file": scene_file}])]


def generate_launch_description():
    return LaunchDescription([*ARGUMENTS, OpaqueFunction(function=setup)])

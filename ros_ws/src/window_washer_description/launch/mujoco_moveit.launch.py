"""MoveIt + RViz with the xArm7 simulated in MuJoCo (window_washer mujoco_arm): real contact forces. Safe to run anywhere.

Like fake_moveit.launch.py, but the mujoco_arm node stands in for ros2_control and its fake hardware.
Arguments: scene_xml (a scene MJCF, default the window scene), params_file (default poc.yaml: home_q), show_rviz (true).
"""
import importlib.util
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from uf_ros_lib.moveit_configs_builder import MoveItConfigsBuilder

_spec = importlib.util.spec_from_file_location("tool", os.path.join(os.path.dirname(__file__), "tool.py"))
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def _include(package, launch_file, arguments):
    path = os.path.join(get_package_share_directory(package), "launch", launch_file)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=arguments.items())


def _moveit(context):
    # the same configuration as xarm_moveit_config/launch/_robot_moveit_fake.launch.py builds ("limited": +-180 deg)
    config = MoveItConfigsBuilder(context=context, controllers_name="fake_controllers", limited=True,
                                  ros2_control_plugin="uf_robot_hardware/UFRobotFakeSystemHardware",
                                  **tool.tool_launch_arguments()).to_moveit_configs()
    return [_include("xarm_description", "_robot_description.launch.py", {"robot_description": yaml.dump(config.robot_description)}),
            _include("xarm_moveit_config", "_robot_moveit_common2.launch.py",
                     {"moveit_config_dump": yaml.dump(config.to_dict()), "no_gui_ctrl": "false",
                      "show_rviz": LaunchConfiguration("show_rviz")})]


def generate_launch_description():
    scene = os.path.join(get_package_share_directory("window_washer_description"), "mjcf", "scene_window.xml")
    # window_washer depends on this package, so it is no dependency in package.xml
    parameters = os.path.join(get_package_share_directory("window_washer"), "config", "poc.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("scene_xml", default_value=scene, description="MuJoCo scene with the arm and the surface"),
        DeclareLaunchArgument("params_file", default_value=parameters, description="parameters of the run (home_q)"),
        DeclareLaunchArgument("show_rviz", default_value="true"),
        Node(package="window_washer", executable="mujoco_arm", output="screen",
             parameters=[LaunchConfiguration("params_file"), {"scene_xml": LaunchConfiguration("scene_xml")}]),
        OpaqueFunction(function=_moveit),
        *tool.camera_tf_nodes(),
    ])

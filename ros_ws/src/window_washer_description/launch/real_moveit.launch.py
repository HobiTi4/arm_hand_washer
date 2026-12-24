"""MoveIt with the REAL xArm7 carrying the squeegee tool.

MOVES THE REAL ARM. Run only by a person standing at the emergency stop, with workspace limits,
low speed and the tool payload/TCP set in the controller. Never run by automation or Claude.
Usage: ros2 launch window_washer_description real_moveit.launch.py robot_ip:=<controller IP>
"""
import importlib.util
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

_spec = importlib.util.spec_from_file_location("tool", os.path.join(os.path.dirname(__file__), "tool.py"))
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot_ip", description="xArm controller IP (no default on purpose)"),
        tool.planner_setting(),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare("xarm_moveit_config"), "launch", "_robot_moveit_realmove.launch.py"])),
            launch_arguments={**tool.tool_launch_arguments(), "robot_ip": LaunchConfiguration("robot_ip")}.items(),
        ),
        tool.limit_path_error(),
        *tool.camera_tf_nodes(),
    ])

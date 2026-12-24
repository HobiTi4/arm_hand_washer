"""MoveIt + RViz with a simulated (fake hardware) xArm7 carrying the squeegee tool. Safe to run anywhere."""
import importlib.util
import os

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

_spec = importlib.util.spec_from_file_location("tool", os.path.join(os.path.dirname(__file__), "tool.py"))
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def generate_launch_description():
    return LaunchDescription([
        tool.planner_setting(),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare("xarm_moveit_config"), "launch", "_robot_moveit_fake.launch.py"])),
            launch_arguments={**tool.tool_launch_arguments(), "no_gui_ctrl": "false"}.items(),
        ),
        *tool.camera_tf_nodes(),
    ])

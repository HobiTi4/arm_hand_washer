"""xarm_ros2 launch arguments that put the printed squeegee tool on the xArm7 flange, and a setting of the motion planner.

Shared by the launch files in this directory; the tool's values come from config/tool.yaml (generated).
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch.actions import ExecuteProcess, Shutdown
from launch.logging import launch_config
from launch_ros.actions import Node, SetParameter
from uf_ros_lib.moveit_configs_builder import MoveItConfigsBuilder

PATH_ERROR = 0.025      # [rad] any joint of the arm may be this far from where the trajectory has it now


def _tool():
    share = get_package_share_directory("window_washer_description")
    with open(os.path.join(share, "config", "tool.yaml")) as f:
        return share, yaml.safe_load(f)


def planner_setting():
    """How closely OMPL checks a path for collisions, as a share of the joint space (its default is 0.01). It has to come
    before the MoveIt include. With the default the tool cut corners of the window recess between two checks, and MoveIt's
    final check then refused the path."""
    return SetParameter("ompl.xarm7.longest_valid_segment_fraction", 0.001)


def camera_tf_nodes():
    """Static transform <camera_parent> -> camera_link for the depth camera (none if it is not mounted).

    The RealSense driver publishes camera_link -> its optical frames itself.
    """
    _, tool = _tool()
    if "camera_parent" not in tool:
        return []
    x, y, z = (str(v) for v in tool["camera_xyz"])
    roll, pitch, yaw = (str(v) for v in tool["camera_rpy"])
    return [Node(package="tf2_ros", executable="static_transform_publisher", name="camera_mount_tf", output="log",
                 arguments=["--x", x, "--y", y, "--z", z, "--roll", roll, "--pitch", pitch, "--yaw", yaw,
                            "--frame-id", tool["camera_parent"], "--child-frame-id", "camera_link"])]


def end_launch(reason, failed=lambda event: True):
    """on_exit of a process nobody may go on without. Not during a shutdown: a second one would send another SIGINT to all
    nodes and interrupt what they still write."""
    return lambda event, context: Shutdown(reason=reason) if failed(event) and not context.is_shutdown else None


def limit_path_error():
    """Process that makes the trajectory controller abort a motion when a joint is more than PATH_ERROR off its trajectory.

    After the computer froze for a moment the controller commands at once where the arm should be by now, a jump. xarm_ros2
    allows 1 rad and does not check joint 7 at all. ArmExecutor sends its own limits with every goal; this one is for all other
    goals (RViz "Execute", `ros2 action send_goal`). If it cannot be set, the launch ends.
    """
    path = os.path.join(launch_config.log_dir, "path_error.yaml")
    with open(path, "w") as f:
        yaml.safe_dump({"/**": {"ros__parameters": {"constraints": {f"joint{i}": {"trajectory": PATH_ERROR} for i in range(1, 8)}}}}, f)
    # ros2 param load ends with 0 even if a parameter was refused
    command = ('out=$(ros2 param load --no-daemon --timeout 60 /xarm7_traj_controller "$1" 2>&1); echo "$out"; '
               '[ "$(grep -c successful <<< "$out")" = 7 ]')
    return ExecuteProcess(cmd=["bash", "-c", command, "limit_path_error", path], output="screen",
                          on_exit=end_launch("the path error of the controller is not limited", lambda event: event.returncode != 0))


def tool_launch_arguments():
    share, tool = _tool()
    vec = lambda v: '"' + " ".join(f"{x:.6f}" for x in v) + '"'  # xarm_ros2 expects quoted "x y z"
    return {
        "dof": "7",
        "robot_type": "xarm",
        "add_other_geometry": "true",
        "geometry_type": "mesh",
        "geometry_mass": str(tool["mass"]),
        "geometry_mesh_filename": "file://" + os.path.join(share, "meshes", tool["mesh"]),
        "geometry_mesh_origin_xyz": '"0 0 0"',
        "geometry_mesh_origin_rpy": '"0 0 0"',
        "geometry_mesh_tcp_xyz": vec(tool["tcp_xyz"]),
        "geometry_mesh_tcp_rpy": vec(tool["tcp_rpy"]),
    }


def simulated_moveit_config(context):
    """The configuration that xarm_moveit_config/launch/_robot_moveit_fake.launch.py builds ("limited": +-180 deg), with the tool."""
    return MoveItConfigsBuilder(context=context, controllers_name="fake_controllers", limited=True,
                                ros2_control_plugin="uf_robot_hardware/UFRobotFakeSystemHardware",
                                **tool_launch_arguments()).to_moveit_configs()

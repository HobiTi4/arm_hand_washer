"""xarm_ros2 launch arguments that put the printed squeegee tool on the xArm7 flange, and a setting of the motion planner.

Shared by the launch files in this directory; the tool's values come from config/tool.yaml (generated).
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch_ros.actions import Node, SetParameter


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

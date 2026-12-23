"""docker/patches/xarm_effort_states.patch: the hardware class of the real arm puts the joint torques into /joint_states.

No arm and no xArm SDK here: the class is compiled from the sources in the image against a stub of the driver, the only part
that talks to an arm (xarm_driver_stub/), and runs in the real controller_manager with the controller config of xarm_ros2.
"""
import os
import subprocess
import time
from pathlib import Path

import pytest
from helpers import start, stop

XARM = Path("/ws/src/xarm_ros2/xarm_controller")
STUB = Path(__file__).parent / "xarm_driver_stub"
JOINTS = [f"joint{i}" for i in range(1, 8)]


def build_overlay(prefix):
    """`prefix` = an ament prefix with a package xarm_controller that hides the installed one: same class, stub driver."""
    import shutil
    share, index = prefix / "share" / "xarm_controller", prefix / "share" / "ament_index" / "resource_index"
    for d in (share, prefix / "lib", index / "packages", index / "hardware_interface__pluginlib__plugin"):
        d.mkdir(parents=True)
    shutil.copy(XARM / "package.xml", share)
    shutil.copy(XARM / "uf_hardware_interface_plugins.xml", share)
    (index / "packages" / "xarm_controller").touch()
    (index / "hardware_interface__pluginlib__plugin" / "xarm_controller").write_text(
        "share/xarm_controller/uf_hardware_interface_plugins.xml\n")
    ros = Path("/opt/ros/jazzy")
    subprocess.run(["g++", "-std=c++17", "-shared", "-fPIC", "-w", f"-I{STUB}", f"-I{XARM / 'include'}",
                    *(f"-I{d}" for d in sorted((ros / "include").iterdir()) if d.is_dir()),
                    str(XARM / "src/hardware/uf_robot_system_hardware.cpp"),
                    "-o", str(prefix / "lib" / "libuf_robot_hardware.so"), f"-L{ros / 'lib'}", "-lrclcpp", "-lhardware_interface",
                    "-lcontroller_manager_msgs__rosidl_typesupport_cpp", "-lstd_msgs__rosidl_typesupport_cpp"], check=True)


def urdf():
    """Seven joints with the interfaces xarm7.ros2_control.xacro declares: effort is not among them."""
    joints = "".join(f'<link name="link{i}"/><joint name="joint{i}" type="continuous"><parent link="link{i - 1}"/>'
                     f'<child link="link{i}"/><axis xyz="0 0 1"/></joint>' for i in range(1, 8))
    control = "".join(f'<joint name="{j}"><command_interface name="position"/><command_interface name="velocity"/>'
                      '<state_interface name="position"/><state_interface name="velocity"/></joint>' for j in JOINTS)
    return (f'<robot name="stub"><link name="link0"/>{joints}<ros2_control name="stub" type="system"><hardware>'
            '<plugin>uf_robot_hardware/UFRobotSystemHardware</plugin>'
            f'<param name="robot_ip">Rno-arm-stub</param></hardware>{control}</ros2_control></robot>')


@pytest.mark.skipif(XARM.exists() and not Path("/ws/patches").exists(), reason="image older than docker/patches: pull or build it")
def test_joint_states_of_the_real_hardware_class_have_the_torques(ros, tmp_path):
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    build_overlay(tmp_path)
    env = {**os.environ, "AMENT_PREFIX_PATH": f"{tmp_path}:{os.environ['AMENT_PREFIX_PATH']}"}
    node = ros.create_node("effort_states_test")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_publisher(String, "/robot_description", latched).publish(String(data=urdf()))
    got = []
    node.create_subscription(JointState, "/joint_states", got.append, 10)
    config = "/ws/install/xarm_controller/share/xarm_controller/config/xarm7_controllers.yaml"
    procs = [start(["ros2", "run", "controller_manager", "ros2_control_node", "--ros-args", "--params-file", config], env=env),
             start(["ros2", "run", "controller_manager", "spawner", "joint_state_broadcaster"], env=env)]
    try:
        t0 = time.monotonic()
        while not got and time.monotonic() < t0 + 40.0 and procs[0].poll() is None:
            ros.spin_once(node, timeout_sec=0.1)
        assert got, "no /joint_states"
        js = got[-1]
        assert len(js.effort) == len(js.name)
        assert dict(zip(js.name, js.effort, strict=True)) == pytest.approx({j: 10.0 * (i + 1) for i, j in enumerate(JOINTS)})
        assert dict(zip(js.name, js.position, strict=True)) == pytest.approx({j: 0.1 * (i + 1) for i, j in enumerate(JOINTS)})
    finally:
        node.destroy_node()
        for p in reversed(procs):
            stop(p)

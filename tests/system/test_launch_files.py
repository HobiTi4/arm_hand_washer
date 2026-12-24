"""The MoveIt launch files share the planner setting. Only their descriptions are built here, nothing is launched."""
import importlib.util

import pytest
import simlib

LAUNCH = simlib.CONFIG.parent / "launch"


@pytest.mark.parametrize("name", ["fake_moveit", "mujoco_moveit", "real_moveit"])
def test_planner_setting_comes_before_moveit(name):
    pytest.importorskip("window_washer_msgs.msg", reason="needs the built workspace")
    from launch.actions import IncludeLaunchDescription, OpaqueFunction
    from launch_ros.actions import SetParameter
    spec = importlib.util.spec_from_file_location(name, LAUNCH / f"{name}.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actions = module.generate_launch_description().entities
    settings = [i for i, a in enumerate(actions) if isinstance(a, SetParameter)]
    moveit = [i for i, a in enumerate(actions) if isinstance(a, (IncludeLaunchDescription, OpaqueFunction))]
    assert len(settings) == len(moveit) == 1 and settings[0] < moveit[0]

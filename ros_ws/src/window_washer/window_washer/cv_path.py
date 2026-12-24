"""Import this module before `classes` or `synth`: it makes the scripts of cv/ importable for the nodes.

window_washer_description installs them (share/window_washer_description/cv). Without ROS, tests/conftest.py adds cv/ itself.
"""
import os
import sys

try:
    from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
except ImportError:                                     # no ROS here
    pass
else:
    try:
        sys.path.append(os.path.join(get_package_share_directory("window_washer_description"), "cv"))
    except PackageNotFoundError:
        pass

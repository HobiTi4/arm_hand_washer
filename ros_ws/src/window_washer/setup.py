from glob import glob

from setuptools import find_packages, setup

package_name = "window_washer"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/poc.yaml", "config/wipe.rviz"]),
        ("share/" + package_name + "/launch", ["launch/wipe.launch.py"]),
        ("share/" + package_name + "/models", glob("models/*.onnx")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="HobiTi4",
    maintainer_email="180735909+HobiTi4@users.noreply.github.com",
    description="Window washer nodes and libraries: the window model, wiping, monitoring.",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        # one line per node: "<name> = window_washer.<module>:main",
        "window_source = window_washer.window_source:main",
        "contact_monitor = window_washer.contact_monitor:main",
        "scene_objects = window_washer.scene_objects_node:main",
        "perception = window_washer.perception:main",
        "sim_camera = window_washer.sim_camera:main",
        "safety_monitor = window_washer.safety_monitor:main",
        "run_recorder = window_washer.run_recorder:main",
        "window_gate = window_washer.window_gate:main",
        "window_manual = window_washer.window_manual:main",
        "mujoco_arm = window_washer.mujoco_arm:main",
        "wipe_scenario = window_washer.wipe_scenario:main",
    ]},
)

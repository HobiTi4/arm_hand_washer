# Official multi-arch image (amd64 + arm64); osrf/ros:jazzy-desktop is amd64-only, so the desktop
# packages (RViz etc.) are installed on top of ros-base instead.
FROM ros:jazzy-ros-base

# UFactory xarm_ros2, pinned to a commit of its jazzy branch (bump deliberately), with all submodules;
# MoveIt 2 with its Python bindings; the RealSense ROS driver for the depth camera.
# The xarm_ros2 dependencies are listed explicitly instead of `rosdep install` (all of them are apt packages,
# nothing comes from pip). After bumping XARM_ROS2_COMMIT, regenerate the list from the output of
#   rosdep install --from-paths /ws/src --ignore-src -r -s
ARG XARM_ROS2_COMMIT=082c1a72a5dd47f81b052a987998abfc619f0dbc
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        python3-colcon-common-extensions \
        python3-pip \
        python3-vcstool \
        ros-jazzy-desktop \
        ros-jazzy-moveit \
        ros-jazzy-moveit-py \
        ros-jazzy-realsense2-camera \
        ros-jazzy-controller-manager \
        ros-jazzy-controller-manager-msgs \
        ros-jazzy-diff-drive-controller \
        ros-jazzy-gz-ros2-control \
        ros-jazzy-gz-sim-vendor \
        ros-jazzy-hardware-interface \
        ros-jazzy-joint-state-broadcaster \
        ros-jazzy-joint-state-publisher \
        ros-jazzy-joint-trajectory-controller \
        ros-jazzy-moveit-servo \
        ros-jazzy-ros-gz-bridge \
        ros-jazzy-ros-gz-sim \
        ros-jazzy-sdformat-vendor \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /ws/src \
    && git clone -b jazzy https://github.com/xArm-Developer/xarm_ros2.git /ws/src/xarm_ros2 \
    && git -C /ws/src/xarm_ros2 checkout "$XARM_ROS2_COMMIT" \
    && git -C /ws/src/xarm_ros2 submodule update --init --recursive \
    && . /opt/ros/jazzy/setup.sh \
    && cd /ws \
    && colcon build --symlink-install

COPY requirements.lock /tmp/requirements.lock

# Hash-pinned wheels only. Ubuntu 24.04 marks the system Python as externally managed (PEP 668); the image is
# single-purpose, so install into it directly. numpy stays < 2 (docker/constraints.txt) to keep the ABI of the
# ROS Python packages built against the system numpy 1.26.
# Then a non-root user: noble images already have `ubuntu` with uid 1000, replace it with `dev`
# (uid 1000 matches the usual host user so mounted files stay writable).
RUN pip3 install --no-cache-dir --break-system-packages --ignore-installed --only-binary :all: --require-hashes \
        -r /tmp/requirements.lock \
    && if id ubuntu >/dev/null 2>&1; then userdel -r ubuntu; fi \
    && useradd --create-home --uid 1000 dev \
    && chown -R dev:dev /ws \
    && echo 'source /opt/ros/jazzy/setup.bash; source /ws/install/setup.bash 2>/dev/null; source /project/ros_ws/install/setup.bash 2>/dev/null' >> /home/dev/.bashrc

# Pager for reading logs in the container. A separate last layer, so adding small tools does not invalidate the
# heavy layers above (the xarm_ros2 build and the pip install).
RUN apt-get update && apt-get install -y --no-install-recommends less \
    && rm -rf /var/lib/apt/lists/*

USER dev

# Joint torques of the real arm: upstream reads them from the controller but does not pass them to ros2_control, so
# /joint_states has no effort and contact_monitor nothing to work with. Only the real hardware class changes, fake hardware
# stays as it is. `git apply` fails the build if a new XARM_ROS2_COMMIT no longer fits. A separate layer after the heavy ones,
# so a changed patch rebuilds one package.
COPY docker/patches /ws/patches
RUN git -C /ws/src/xarm_ros2 apply -v /ws/patches/xarm_effort_states.patch \
    && . /opt/ros/jazzy/setup.sh \
    && cd /ws \
    && colcon build --symlink-install --packages-select xarm_controller

WORKDIR /project

"""Names and meaning of the topics, services and actions shared by the nodes (no ROS imports).

/window (window_msg.WINDOW_TOPIC) is the surface to wipe, in link_base, and has exactly ONE publisher in a run: window_gate
(perception), window_manual or window_source.
"""
# window_washer_msgs/Window in link_base: perception results. Only complete ones: all four edges seen, if needed combined from
# several arm poses. With a missing edge perception publishes nothing and logs which one.
WINDOW_RAW_TOPIC = "/window_raw"
NEW_SEARCH_SERVICE = "/window_gate/new_search"          # std_srvs/Trigger: forget the window, accept a new one
PERCEPTION_RESET_SERVICE = "/perception/reset"          # std_srvs/Trigger: forget the points collected so far
# std_msgs/String with window_msg.WINDOW_QOS (latched), in words for the operator: what is still missing for a window ("bottom edge
# of the window not seen yet"), what is wrong with the pictures, or the window found. Pictures of a moving arm do not change it.
PERCEPTION_STATUS_TOPIC = "/perception/status"
# sensor_msgs/Image, rgb8, for people only: the camera picture with the classes, the surface found and the status, <= 2 Hz. Pictures
# that were not evaluated (the arm moves) say so. Costs nothing while nobody subscribes.
PERCEPTION_IMAGE_TOPIC = "/perception/image"

# std_msgs/String, the reason; reliable + volatile, so any publisher (also `ros2 topic pub`) matches. Any node may publish it; the
# sender repeats it (~10 Hz) while the cause lasts, until the state is STOPPED. Two parts act on it independently, so a dead
# process cannot block a stop: the executor cancels its goal and refuses every motion, and safety_monitor cancels all goals of
# TRAJECTORY_ACTION itself. The arm holds its position. Only RESET_SERVICE clears a stop, START_SERVICE never does.
STOP_TOPIC = "/wipe/stop"
RESET_SERVICE = "/wipe/reset"                           # std_srvs/Trigger, called by the operator
START_SERVICE = "/wipe/start"                           # std_srvs/Trigger: the operator confirms the plan, the arm may move

# std_msgs/String with window_msg.WINDOW_QOS (latched): the state of the run, see format_state. Published by the scenario.
STATE_TOPIC = "/wipe/state"
IDLE = "IDLE"                           # nothing planned
SEARCHING = "SEARCHING"                 # moving between view poses, waiting for /window
PLANNING = "PLANNING"
WAIT_CONFIRM = "WAIT_CONFIRM"           # detail: press_depth, coverage and notes of the plan
TRANSFER = "TRANSFER"                   # collision-free motion off the surface. The arm may stand first, detail: ..., BY_ITSELF
LANE = "LANE"                           # detail: index of the lane in the plan, from 0; then for people "lane 2 of 8 from the left"
MEASURE = "MEASURE"                     # dry run with stop_at_corners: the arm stands in a corner of the surface until START_SERVICE
DONE = "DONE"
STOPPED = "STOPPED"                     # detail: the reason
BY_ITSELF = "the arm will move by itself"               # end of a detail while the arm stands within a run
MOVING_STATES = (SEARCHING, TRANSFER, LANE)             # the arm may move: safety_monitor and run_recorder are active

PLAN_MARKERS_TOPIC = "/wipe/plan_markers"   # visualization_msgs/MarkerArray, latched: the plan, shown by config/wipe.rviz

WRENCH_TOPIC = "/contact_wrench_estimate"   # geometry_msgs/WrenchStamped in link_tcp; force.z > 0 presses into the surface
FORCE_ZERO_SERVICE = "/contact_monitor/zero"            # std_srvs/Trigger: the blade is in the air now, take this as 0 N
FORCE_TRUE_TOPIC = "/contact_force_true"    # std_msgs/Float64 [N], MuJoCo arm only: the simulated normal force

JOINT_STATES_TOPIC = "/joint_states"
TRAJECTORY_ACTION = "/xarm7_traj_controller/follow_joint_trajectory"    # same for fake hardware, MuJoCo and the real arm

# Defaults of realsense2_camera with align_depth; the simulated camera publishes the same topics.
COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"         # 16UC1, mm
CAMERA_INFO_TOPIC = "/camera/camera/color/camera_info"
LABEL_TOPIC = "/camera/camera/label/image_raw"  # mono8, sim_camera only: the exact class ids of cv/classes.py ("oracle")


def format_state(state, detail=""):
    """Text of a STATE_TOPIC message: "LANE: 2", "STOPPED: force 41 N > 35 N", "DONE"."""
    return f"{state}: {detail}" if str(detail) else state


def parse_state(text):
    """(state, detail) of a STATE_TOPIC message."""
    state, _, detail = text.partition(": ")
    return state, detail

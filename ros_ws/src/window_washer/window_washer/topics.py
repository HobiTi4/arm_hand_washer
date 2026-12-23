"""Topic, service and action names shared by the nodes (no ROS imports). /window itself is in window_msg.py."""
WINDOW_RAW_TOPIC = "/window_raw"            # window_washer_msgs/Window: every perception result, unfiltered
WINDOW_SEARCH_SERVICE = "/window_gate/search"   # std_srvs/Trigger: forget the found window, search again
STOP_TOPIC = "/wipe/stop"                   # std_msgs/String, the reason; any node may publish: the arm stops at once
STATE_TOPIC = "/wipe/state"                 # std_msgs/String, latched: the scenario's current state
START_SERVICE = "/wipe/start"               # std_srvs/Trigger: the operator confirms the motion after seeing the plan
FORCE_TRUE_TOPIC = "/contact_force_true"    # std_msgs/Float64 [N], MuJoCo arm only: the simulated normal force
JOINT_STATES_TOPIC = "/joint_states"
TRAJECTORY_ACTION = "/xarm7_traj_controller/follow_joint_trajectory"    # same for fake hardware, MuJoCo and the real arm
# Defaults of realsense2_camera with align_depth; the simulated camera publishes the same topics.
COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"         # 16UC1, mm
CAMERA_INFO_TOPIC = "/camera/camera/color/camera_info"
